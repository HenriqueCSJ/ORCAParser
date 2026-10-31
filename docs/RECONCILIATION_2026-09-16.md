# Source reconciliation and development handoff — 2026-09-16

The parser and Workbench development sources were reconciled on `orca-workbench`
in commit **`61bc9e0`**, `Reconcile Workbench development and harden startup and
batch handling`. This document records the recovered work, new repairs, verified
behavior, and remaining limits. It is a dated checkpoint, not a release or a
claim that every scientific display has been validated.

## Starting state and preservation

The checkout was on `main` at `e82c7f5` (2026-05-15), while the existing
`orca-workbench` branch retained development through `3b529ff` (2026-08-04).
Newer Workbench files, tests, and `*-NotebookAW.py` copies were untracked.
Automatic plugin discovery imported those copies alongside canonical modules,
causing duplicate plugin registration, failed startup, and 19 test-collection
errors. The origin of the duplicate filenames was not established.

Before changing branches, overlapping untracked files and duplicate copies
were preserved with relative paths intact under the local, ignored
`.codex_recovery/2026-09-16_reconciliation/` folder. The existing development
branch was activated, saved local Workbench changes were restored, and newer
duplicate-file implementations were promoted to canonical filenames after
comparison. Most copies matched the August checkpoint after newline
normalization. The old tracked `main` source remains available at `e82c7f5`.
No history was rewritten and no remote push was performed.

The recovery hold also retains the old generated `orca_parser.egg-info`
metadata, whose duplicate-file entries contaminated the first wheel attempt.
The accepted wheel was built with fresh metadata and build directories.
Keep the hold for selective comparison; do not copy it wholesale over later work.
It contains local originals and is intentionally excluded from Git and packages.

## Architecture and ownership

| Area | Main files | Responsibility |
| --- | --- | --- |
| Parser bootstrap and extension contracts | `orca_parser/plugin_discovery.py`, `plugin_bundle.py`, `parser_section_registry.py`, `job_family_registry.py` | Discover valid modules and register domain parsers, aliases, family metadata, writer hooks, and CLI options. |
| Extraction | `orca_parser/parser.py`, `orca_parser/modules/` | Read ORCA text, resolve shared context, invoke domain modules, retain section errors, and postprocess results. |
| Shared views | `orca_parser/job_snapshot.py`, `job_series.py`, `final_snapshot.py` | Normalize job identity, ordered histories, and selected geometry-dependent properties. |
| CLI and exports | `orca_parser/__main__.py`, `orca_parser/output/`, `output_paths.py` | Discover inputs, plan output names, invoke writers, and build comparisons. |
| Workbench service and interfaces | `orca_workbench/service.py`, `server.py`, `app.py` | Wrap parser/export operations; serve an in-memory FastAPI job store and the Tk interface. |
| Web application | `orca_workbench/web/src/App.tsx`, `api.ts`, `modules/`, `workbenchModules/` | Intake, polling, selection, property visibility, and domain-specific workspaces. |

Keep ORCA extraction in parser modules and reuse their results in the Workbench.
Repeated printed blocks require explicit cycle, density, and root context. A
successful outer parse can contain `<section>_parse_error` fields, and a
`final_snapshot` label alone does not establish calculation convergence.
ORCA root numbers and energy-ranked spectroscopic labels remain distinct.
The existing [workspace architecture notes](../orca_workbench/web/src/workbenchModules/README.md)
and [property visualization standard](../orca_workbench/PROPERTY_VISUALIZATION_STANDARD.md)
describe frontend ownership in more detail.

## Existing development retained

The checkpoint restores the later parser/Workbench lineage rather than treating
all recovered code as newly written in this repair:

- Final, density-aware NBO/NPA block selection and provenance; exact SCF heading
  recognition and iteration histories; plain EOM-CCSD block recognition.
- CLI source-buffer release, compact comparison snapshots, recursive input
  handling, and earlier batch-comparison fixes.
- Vibrational parsing, TDDFT/root-following trajectories, shared spectrum and
  transition-orbital support, and later regression coverage.
- Additional local changes in `coupled_cluster.py`, `density_analysis.py`,
  `scf.py`, and `surface_scan.py`, including their corresponding tests.
- Local Workbench molecule-graph support and API tests, the spectra master
  workspace, shared spectral datasets, population workspace/registry/styles,
  and the RDKit dependency.

## New repairs in `61bc9e0`

### Startup and output names

Plugin discovery now excludes private module names and filenames that are not
valid Python identifiers. Backup/sync copies therefore cannot execute during
discovery. Two valid modules declaring the same plugin key still raise an error.
`tests/test_plugin_discovery.py` verifies exclusion, valid loading, and repeated
bootstrap behavior.

`orca_parser/output_paths.py` provides one naming rule for CLI, FastAPI, and Tk
batches. Unique names are retained. Collisions use the shortest distinguishing
parent suffix, then input extensions or numeric suffixes where necessary. The
planner accounts for case/sanitization collisions, reserves existing input
stems, terminates for identical parents, and bounds generated stems at 200
characters. `tests/test_output_paths.py` covers these cases. This protects
destinations within a planned batch; it is not a cross-run file versioning or
concurrent-export locking system.

### Export and batch failures

`service.py` preplans per-file export options. When all export switches are off,
it does not create an output directory. A directory-creation failure is returned
as an export warning while parsed data remains available.

FastAPI and Tk batch runners catch unexpected per-job failures, mark those jobs
failed, and continue later jobs. Planning failures mark unfinished jobs failed;
finalization always leaves the batch terminal. A completed batch can therefore
contain failed jobs or export warnings: inspect individual results.

### Selected-job details

`App.tsx` associates properties, snapshots, and provenance with their owning job
ID. Obsolete successes and errors cannot replace the current selection. Pending
or failed selections clear old details, while ordinary polling preserves the
user's property selection.

`orca_workbench/web/tests/workbench-job-details.cjs` provides the focused
`npm run test:job-details` regression. It starts a temporary local Vite server
and uses mocked metadata responses in a headless browser. It exercises late
successes/failures, pending/failed selections, and polling without calculation
files, screenshots, or scientific figure exports.

### Installation and packaging

The Workbench extra includes FastAPI, Uvicorn, and RDKit; `test` and `dev` also
include HTTPX and the parser test dependencies. Console entry points include
`orca_parser`, `orca_workbench`, and `orca_workbench_tk`. A wheel built after the
frontend includes its HTML, favicon, JavaScript, and CSS through `package_data`.
The [README](../README.md#development-checks-and-distributable-wheels) documents
the install/build sequence and browser test configuration.

Generated root/Workbench output and frontend test-result folders are ignored.
Private fixtures, recovery files, dependencies, and temporary validation files
remain local rather than being included in the checkpoint.

## Validation performed

The collected Python suite contained 126 cases. The following two disjoint runs
used PowerShell from the repository root, with third-party pytest plugin
autoload disabled for the test processes:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
python -m pytest tests/test_casscf_parser.py tests/test_flawless_regressions.py tests/test_rdb_lmmp_regressions.py tests/test_privacy_guardrails.py -q -ra -p no:cacheprovider
python -m pytest tests --ignore=tests/test_casscf_parser.py --ignore=tests/test_flawless_regressions.py --ignore=tests/test_rdb_lmmp_regressions.py --ignore=tests/test_privacy_guardrails.py -k 'not test_workbench_geometry_render_endpoint_uses_parsed_geometry' -q -ra -p no:cacheprovider
```

| Check | Observed result |
| --- | --- |
| First Python group | 58 passed in 598.08 seconds. |
| Remaining Python group | 66 passed, 1 skipped, 1 deselected in 8.79 seconds. |
| Combined Python coverage | **124 passed, 1 skipped, 1 deselected.** |
| `python -m orca_parser --help`; `python -m orca_workbench --help` | Both passed normally, without diagnostic import filtering. |
| `npm run build` in `orca_workbench/web` | Passed; 98 modules transformed. Existing bundle-size warning remains. |
| `npm run test:job-details` in `orca_workbench/web` | Passed, including an independent root rerun after worker validation. |
| Clean wheel and isolated installation | Passed; imports resolved from the isolated installation, not the checkout. |
| Installed-wheel behavior | Parser/Workbench module launchers, API health, bundled HTML, and referenced JavaScript/CSS passed. |
| Wheel contents | App code/assets and launchers present; no NotebookAW copies, private fixtures, tests, recovery files, or `node_modules`. |
| Whitespace and tracked-private-artifact checks | Passed, including staged source checks. |

The verified wheel is retained locally at
`.pytest_tmp/reconciliation-package/wheels-clean/orca_parser-1.0.0-py3-none-any.whl`;
the isolated installation is at `.pytest_tmp/reconciliation-package/install/`.
These are temporary local validation outputs, not published release artifacts.
Neither the global Python environment nor WSL was changed.

### Explicit coverage limits

- The skipped vibration case requires a user-supplied real Raman sample that
  was unavailable. Private fixture coverage can differ on another machine.
- `test_workbench_geometry_render_endpoint_uses_parsed_geometry` was deliberately
  deselected. The optional scientific renderer was installed, but actual figure
  rendering/approval was outside the software repair scope.
- The broad legacy `npm run test:ui` visual/export smoke was not rerun. The
  focused mocked test does not establish domain-wide UI or export correctness.
- The production build still reports a large main JavaScript chunk, about
  1.62 MB uncompressed. Code splitting remains follow-up work.
- Density-sidecar prefix matching and scan-frame validation were advisory
  concerns from the review, not fixes included in this checkpoint.
- No ORCA calculation was launched and no scientific artifact was approved.
  Temporary reports produced by regression tests are test outputs.

## Operational notes and continuation

Windows Git initially reported `unable to append to '.git/logs/HEAD': Invalid
argument`. Branch switching and checkpoint creation succeeded using the
command-scoped `-c windows.appendAtomically=false` option; no global Git setting
was changed. Automatic maintenance/repacking continued after the source commit
was created and has since finished. The source/index contents were verified.

An attempted optional deletion of two test folders was blocked by automatic
review. They were instead preserved intact under the ignored
`.pytest_tmp/reconciliation-workbench/` after source/destination boundary checks.
No cleanup approval is pending.

Continue development on `orca-workbench`. Preserve the recovery hold, use
scoped commits after relevant checks, and retain provenance when changing
scientific extraction. A future release pass should explicitly cover the broad
UI/export flows and optional renderer. The historical June worklog is preserved
in [CLAUDE_WORKLOG.md](../CLAUDE_WORKLOG.md); its older validation claims describe
that earlier iteration only. Full local project memory and dated task records
are maintained in Obsidian outside the repository.

## Agent record

Runtime-observed identities for the source reconciliation were
`gpt-6-astra` / family `other` / effort `ultra` for all three agents. These are
observed values, not identities inferred from nicknames or requested routing.

| Canonical agent | Concrete work | Reconciliation status | Subagents |
| --- | --- | --- | ---: |
| `/root` | Preservation, integration, discovery guard, packaging, final verification, commit, documentation | Complete | 2 |
| `/root/parser_review` | Parser lineage comparison, regression checks, independent naming/discovery review | Complete; advisory | 0 |
| `/root/workbench_review` | Shared naming, batch handling, selected-job state, Python/browser regressions | Complete; root-verified | 0 |

The subsequent documentation pass reused `/root/parser_review` for a bounded
read-only completeness audit; root owns the documentation and commit. No new
workers or subworkers were created for that pass.

That pass also corrected README wording about the private UI-smoke fixture,
shared destination naming, SCF traces/tolerances, and the distinction between
last-reported snapshot selection and convergence. It made no executable-code
changes. Validation for the documentation commit is limited to source-backed
review, local link/file checks, whitespace, and the tracked-file privacy guard;
the application test results above belong to the source checkpoint.
