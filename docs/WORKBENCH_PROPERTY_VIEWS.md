# Workbench property transport

Milestone 4B1 supplies the server protocol; 4B2 adopts catalog-first loading and
complete section scopes in scientific views. Parser plugins remain the owners
of scientific values; these projections never calculate quantities. Milestone
4B3B connects the general explorer to versioned global table queries and pages.
Milestone 4B3C adds generic complete object members for large scientific scopes.

## Negotiation and compatibility

`GET /api/jobs/{job_id}/properties` without options retains the complete legacy
response, including the existing hidden/retained section policy. It does not
build the catalog. `view=full` is equivalent.

New clients first send `X-Workbench-View: catalog` on that same URL. A compatible
server returns `schema: orca-workbench/property-catalog.v1`. An older server can
ignore the header and return the complete legacy response; clients must detect
that response and use it directly. `view=catalog` is also supported. Conflicting
header/query views return 400. Unknown property views and incompatible parameters return 400.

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

## Complete object members

Catalog capability `property_fields: {schema: "orca-workbench/property-fields.v1"}`
enables `POST /api/jobs/{job_id}/property-fields` with JSON
`{revision, property_key, fields: ["literal.member", "spectra"]}`. The response
has that schema, revision, property_key, field_names and fields (the complete
original values keyed by their literal names). Names are deduplicated and
ordered by the catalog's object-member inventory. Empty selections are valid;
hidden/missing properties, nonobjects and unknown members return 400. Missing
or invalid request fields return 422; stale/unparsed revisions return 409.
Revision checks bracket projection. Source arrays, nested matrices, record
indices, nulls, text, units and precision are untouched. Full/scoped/table
response shapes are unchanged. The request body avoids large query URLs for
extensible field inventories.

The client stores complete members separately in `field_scopes[key][name]` as
immutable `{value}` slots. `properties` continues to contain complete sections
only. Readiness covers every declared field before a module count/renderer
runs. Concurrent missing members share in-flight reads; a pending whole-section
read takes precedence. Once field loading has started, complete audits/exports
request only missing members and assemble the section in native member order.
They retain existing value references. Failed requests retry, aborted/late
activations cannot publish, and a 409 follows the same bounded refresh flow as
section requests. Query pages reuse field-owned arrays without downloading
them again. There is no scientific derivation or plugin-parsing parallelism in
this projection.

Built-in CASSCF analysis requires all reported fields except its independent
spectra member. Every electronic spectral method uses the same table/dataset
owners; the spectral scope selects complete first-member contributors using
existing descriptor predicates. Vibrational mode diagnostics still use the
complete vibrations section. The explicit legacy electronic audit first loads
complete contributing sections plus NBO when present. Other modules and legacy
plugins keep complete-section declarations. Future field pruning must be
validated against full shared-model results and complete exports.

## Identity, ownership and races

Scope/table requests require a revision; missing revisions return 400. A stale
revision, or a scoped request without a parsed result, returns 409. Reload the
catalog before retrying. Catalog requests can optionally check a revision.
Complete legacy responses are unversioned; use scoped requests for revision
checks. Each valid response is coherent with one publication, even if another
publication occurs while HTTP encoding finishes. Clients must also guard their
own job activation/selection generation and ignore late responses.

The provenance and snapshots endpoints also accept optional `revision=R`.
They check before and after preparation, returning 409 after replacement while
retaining their exact default response shapes for legacy clients.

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

## Global table queries

Catalogs may advertise `table_queries: {schema: "orca-workbench/table-query.v1",
max_page_size: 10000}`. Only clients receiving this capability use
`view=table-query&revision=R&table=ID&offset=0&limit=50&q=TEXT&sort=COLUMN&descending=false`.
The existing `view=table` and default full response retain their original shapes.
Non-default query parameters are rejected on other views; invalid columns/directions return
400. Query text is limited to 1000 characters. Offsets/limits use the same ranges
as ordinary pages.

`orca-workbench/property-table-query.v1` contains the original descriptor,
revision, total_rows, rows and source_rows, plus matched_rows and
`query: {schema: "orca-workbench/table-query.v1", text, sort, descending}`.
Text is trimmed with browser whitespace rules and lowercased. Filtering examines
every original column, including hidden columns and compact nested JSON. Search
and sorting precede paging over the complete table; an empty result or an offset
beyond its last match returns no rows. Records, missing fields and source array
positions remain unchanged.

The common local grid and server use one portable ordering contract rather than
operating-system locale collation: ascending native numbers compare numerically
before labels; labels use case-insensitive UTF-16 order with natural ASCII digit
runs (leading zeros tie). Structured objects are categorical labels, not code;
arrays join their labels. Descending reverses nonmissing values; absent/null
values remain last in both directions. Equal values retain original source order.
Numeric-looking strings remain strings; source quantities are never coerced or
rescaled. This deliberately replaces the former host-locale-dependent label
ordering while keeping numeric ordering and missing-last behavior.

Each result caches at most eight query indexes and 250,000 source positions
(8-byte indices, plus container overhead). Oversized indexes are computed without
retention. Only cold builds serialize; a short separate cache lock lets prepared
pages remain available during another build. Result publication/progress use
their independent locks. The route rechecks the publication after the query and
returns 409 after replacement. No scientific records are copied into that cache.

The client retains up to four small pages/2000 records per activation. It shares
matching pending requests, validates descriptor/query/revision/length/source
positions, bounds timeouts and clears caches on activation cancellation. Page
data stays outside the scientific property map. A complete section already
loaded by another view supplies its exact canonical records, with no table
request; local queries use the same grid owner and a bounded source-index cache.
This is an access cache, not the later cross-activation canonical result cache.

Tables navigation/counts use catalog descriptors. The shared grid retains its
columns, search, sorting, page/All controls, native source positions and complete
CSV routes. Full/filtered exports collect all required pages before downloading;
table/query/column/job changes suppress old success and error callbacks. Closing
a complete-read observer stops further pages without cancelling shared requests.
Client-assembled complete results use `CompleteTableData`, not a transport page
with a misleading offset/limit or wire schema.
One automatic revision refresh remains bounded; explicit retry after another
409 reloads the catalog. Ordinary page/details retries remain independent.

Closed source details no longer scan all cells. Opening them loads only the
selected complete table before computing its existing profiles and protocol;
closing or changing selection discards their UI ownership. Older catalogs without
the capability still load complete sections, and older full-response servers
retain their existing compatibility path. Page/count limits do not bound the
byte size of a single nested record; explicit All/details/exports may still be
large and remain targets for later worker/rendering work.

## Client publication and plugin requirements

`PropertySession` owns one job activation and revision. The host validates the
catalog's job/revision anchor, publishes an empty property map with the complete
inventory, and loads declared module dependencies as needed. Overlapping requests
share pending section promises. View changes retain those requests and loaded
sections; job/revision changes abort the activation. A late response cannot
publish into a newer activation. Each merge replaces the map and preserves
unchanged source references. One activation is retained, not an unbounded cache
of every opened job. Cross-activation canonical caching is a later milestone.

`property_keys` and the catalog describe the complete inventory; `properties`
contains sections already loaded. Modules declare their complete required keys
through optional `dataScope` callbacks. Undeclared legacy extensions require
complete data. Capabilities defer scientific callbacks while their dependencies
are missing, using lightweight declared availability for navigation. Overview
reads only the catalog/job summary. The inspector's selection list also uses the
inventory. A scientific view waits until its declared sections are complete.
Independent local density/surface files remain usable while calculation details
load; the pending density workspace receives no partial scientific context.

The host retries a revision conflict by refreshing the catalog once per selected
job generation, keeps the selected analysis during that refresh, and exposes a
manual retry after repeated conflicts. Supporting retries remain independent
of scientific section loading. Complete JSON/CSV exports first ensure all selected
sections, then recheck activation and selected-key identity before downloading.
Developer audit preparation ensures the complete property inventory before
mounting/exporting its manifest.
The master Spectra view requests only sections contributing actual spectral
datasets; its closed legacy electronic audit fetches available NBO data when
opened and reuses it thereafter.

Catalog descriptors preserve table IDs and materialized table references across
section load order and selection changes. Bond/population/transition/spectral
owners key their shared models by actual relevant source sections/tables, so an
unrelated section arriving does not repeat their scientific adaptation. The
existing common spectral engine and mutable standalone fallback remain intact.

## Named blocks

A plugin can publish an array of named records with nonempty string `key` and
`title` fields and nested record tables. Discovery collects these locations
during the existing legacy table scan, then appends their leaf tables after all
legacy tables. This avoids another complete tree traversal and preserves every
existing table ID. Ordinary atomic rows and nested orbital/vector metadata are
not expanded. Named descendants retain ancestor cycle guards and original array
positions, including non-record gaps and dotted object keys.

Their descriptors optionally include `block: {key, title, segments}`. Pages
resolve object and array path segments and return complete original records.
The raw-response fallback and catalog materializer use the same identities,
titles, columns and source positions. No new method-specific viewer is added.

The existing electronic spectral adapter consumes these tables and separates
mixed `spectrum_kind`, `source_table` and `soc_corrected` contexts. Native
transition labels, zero-based roots, fractional printed SOC multiplicities,
signed strengths, printed wavelengths/wavenumbers and full source records remain
available. Explicit `rotatory_strength_1e40_cgs` columns carry `10^-40 cgs`
without numerical rescaling. Ambiguous legacy `rotatory_strength_cgs` fields keep
their existing unit contract; a future explicit unit declaration is preferable
to guessing a scale for arbitrary plugins. Named-block sticks CSV appends source
block/kind/SOC fields and complete `source_record_json`; existing flat CSV columns
retain their layout.

`tools/validate_workbench_named_spectra.py` replays captured responses and checks
the retained CASSCF fixture independently against printed source rows. It does
not call the production parser. `web/tests/workbench-named-spectra-fixtures.cjs`
checks the actual collectors/adapter/exports against those descriptors and rows,
and derives benchmark scope keys from the real plugin declarations. All private
inputs and reports remain outside Git.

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

`tools/validate_workbench_table_queries.py` and
`web/tests/workbench-table-query-fixtures.cjs` compare global query positions
through the actual Python and JS owners for every retained table, plus numeric/
nested-JSON cell spelling controls. `tests/test_workbench_table_queries.py` covers
complete global results, cache limits/deduplication, prepared-page availability
during a cold build and replacement races. `web/tests/workbench-paged-tables-ui.cjs`
covers complete exports, canonical reuse, late success/error, revision retry,
lazy profiles and both compatibility paths. `web/tests/workbench-tables-benchmark.cjs`
measures real saved response loading against arbitrary source checkpoints; all
fixtures/reports remain external and no ORCA parsing/calculations are run.
