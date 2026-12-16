# Output opening progress

Implemented 2026-09-19. Large outputs now have a persistent, compact activity
banner beneath the header. It shows the filename, current processing stage and
elapsed time, with completed-file counts for batches. It stays visible on Home
and while the selected calculation's results are downloaded into the interface.
The existing Home layout and scientific views are preserved.

## Behaviour and boundaries

- Intake feedback appears immediately for discovery, sample lookup, native
  pickers and batch submission.
- The backend reports real service boundaries: queued, preparing, parsing,
  optional exporting, summarizing, finished or failed. Reading and extraction
  are one parser operation; there are no invented percentages or time estimates.
- Backend elapsed time excludes queueing and freezes at completion. The small
  banner maintains its own timer, avoiding whole-workspace rerenders each second.
- Batch polling is serial, cancels old requests when the batch changes, and
  retries temporary failures. A ten-second poll timeout exposes a reconnecting
  state instead of continuing to imply live backend status.
- Results loading has a distinct placeholder. Failure or a two-minute transfer
  timeout offers Retry; this timeout applies to retrieving parsed details, not
  to parsing the output. Old detail requests are aborted on selection change,
  failure or retry, with job ownership guards retained.
- Status announcements are separate from the ticking timer. Reduced-motion
  preferences disable decorative animation. The banner wraps at narrow widths.

This change provides activity feedback; it does not increase parsing throughput
or eliminate every main-thread pause when rendering exceptionally large data.
Parser extraction code and scientific output semantics were not changed.

## Verification

Root reran 33 Python tests in the progress, server and service suites. These
include a held parser, independent live status polling, clock advancement,
completion/failure, planning errors, optional observers and a minimal real parse.
The focused browser regression passed: old-response cancellation, selection
preservation, delayed results, failure/retry, timeout/retry, elapsed display,
Home continuity, temporary disconnect/recovery and final indicator removal.
TypeScript and production build passed; the existing bundle-size warning remains.

Root visually checked a deliberately delayed tiny fixture on an isolated server
at desktop and 390px widths, confirmed no horizontal overflow, then released it
and verified the indicator cleared. No browser console errors. This was a UI
fixture, not a new chemistry calculation or a large-file performance benchmark.
The broad specialist/export suite was not rerun.

## Runtime and continuity

Updated production instance: http://127.0.0.1:8768/ (PID 3124, managed session
80129). Health and main-page checks passed; bundle `index-B3C825Q_.js` is served.
The temporary delayed-fixture server was stopped before this instance started.
The existing 8767 instance (PID 41484/session 44856) is retained because it holds
the user's in-memory calculations/fields. It retains its earlier backend code.
These runtime IDs are observations, not persistence guarantees.

Prior Home changes remain in the working tree alongside this iteration. No
commit or push was made. Project state and a full dated task note were updated
in Obsidian.

## Observed worker roster

| Agent | Model / family / effort | Work | Status | Subagents |
| --- | --- | --- | --- | --- |
| `/root` | `gpt-6-astra / other / ultra` (partial identity state) | Frontend lifecycle, root backend review, tests, visual verification, runtime and documentation | Complete | 1 |
| `/root/opening_progress_backend` | `gpt-6-astra / other / ultra` | Backend stages/tests and advisory frontend review | Complete | 0 |

Worker start registration was confirmed in the permanent identity ledger.
