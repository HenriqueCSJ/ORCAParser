# ORCA binary reader 3.4

Use this reader to inspect completed ORCA files without running ORCA. It
is a library plugin owned by Parser. Workbench consumes the same records for
file inspection and field generation. The text parser still operates without
NumPy. It can report the presence of saved files without decoding their arrays.

## Install and find help

From the repository root, run `python -m pip install ".[binary]"` for the
library or `python -m pip install ".[workbench]"` for the application. The
reader requires Python 3.10+ and NumPy 1.23+. For a built wheel use the
wheel path followed by `[binary]` or `[workbench]` inside the quotes. See
[installation](../README.md#installation) for the frontend build and tests.

```bash
python -m orca_parser.manual --list
python -m orca_parser.manual binary
python -m orca_parser.manual native-fields --path
python -m orca_parser.binary --help
```

The offline guides and batch help are available with the base installation.
The individual numerical utilities import NumPy. The plugin name is `binary`
and its version is 3.4. Use `open_reader("binary")` or the dedicated module CLI.
Text section selection with `--sections` is independent.

## Choose the files

- For orbital coefficients, open the GBW-family file itself. For a spatial
  field in Workbench, keep the original `run.gbw` beside the parsed output.
- For a named AO matrix, keep `run.densities` and `run.densitiesinfo` together.
  For indexed CAS states, also retain the parent GBW. A matching `run.out`
  can supply the active range.
- For unindexed QD-NEVPT2 recovery, keep the original `run.gbw`,
  `run.densities` and matching `run.out`. Never remove an existing index to
  trigger QD recovery. Recovery is restricted to a [checked layout](#formats-and-checks).
- CIS and property companions can be read individually. The `files` command
  handles summaries. Use the dedicated utilities to export their arrays.

## Open one calculation

The following example assumes an indexed calculation with its GBW and density
files. Replace `run` with the shared calculation stem. Keep the SQLite index
in a writable local cache outside the calculation directory.

```python
from pathlib import Path
import json
from orca_parser import open_reader

output = Path("run.out")
with open_reader("binary", index_path=Path.home() / ".cache" / "orca" / "reader.sqlite") as reader:
    print(reader.inspect(output, action="list"))
    gbw = reader.read(output.with_suffix(".gbw"))
    print(gbw.kind, gbw.C.shape, gbw.vector_names)
    density = output.with_suffix(".densities")
    menu = reader.summary(density)
    if menu["states"]:
        label = menu["states"][0]
        state = reader.state(density, **label, version=menu["source_version"],
                             active=None if menu["qd"] else menu["active"])
        print(json.dumps(state, allow_nan=False))
    if menu["matrices"]:
        matrix = reader.matrix(density, menu["matrices"][0], version=menu["source_version"])
        print(matrix.shape)
```

`reader.read` returns an orbital object, a CIS vector index, a companion with metadata and named arrays, or the menu for a density container. `reader.summary` returns a JSON-compatible dictionary. The version token binds follow-up selections to the observed files and sidecar membership. Reload the menu after a change. Root numbers follow the source. Active ranges are zero-based and inclusive. A unique printed range is offered for indexed CAS. Without a range the state record contains AO traces. Projection adds descending occupations (`occ`), eigenvectors as columns (`U`), and the spin matrix in the original active basis (`B`). Each column's largest absolute component sets its sign. Degenerate eigenspaces can admit other valid rotations.

The raw GBW coefficient array has shape `[channel, AO, MO]`. Coordinates are in
bohr. Check `vector_names` before assigning units or interpreting the two
stored vectors. `energies_Eh` denotes hartree. NTO weights and raw
vectors cannot be interpreted as electron occupations by position.

## CIS and companion arrays

```python
from orca_parser.binary import read_cis, read_companion

cis = read_cis("run.cis")
print(cis.occupied, cis.virtual)
first = cis.states[0]
print(first.number, first.energy_Eh, cis.state(first.number).shape)

gradient = read_companion("run.engrad")
print(gradient.metadata, list(gradient.arrays))
```

CIS state numbers start at one. A vector is indexed by occupied then virtual
orbital within the reported windows. `read_cis` indexes headers first. Calling
`state` reads one vector. `inspect_cis` checks the vectors by default and can
compare against a matching printed reference. Companion inputs are limited to
64 MiB. `Companion.save` writes the named arrays and `metadata_json` to a new
NPZ file.

## Stream or revisit data

```python
from pathlib import Path
from orca_parser.binary import open_states, open_matrices, read_many, state_map

for dimensions in read_many(sorted(Path(".").glob("*.gbw")), workers="auto",
                            ram_mib=512, transform=lambda g: (g.source.name, g.n)):
    print(dimensions)

# Use an indexed CAS file for this example.
with open_states("run.gbw") as states:
    record, arrays = states.state(*states.keys[0])
    print(record["trace_p"], arrays["r"].shape)

with open_matrices("run.gbw") as matrices:
    print(matrices.matrix(matrices.keys[0]).shape)

for record in state_map("run.gbw", lambda record, arrays: record, workers=4):
    print(record["mult"], record["root"], record["trace_r"])
```

Both state functions accept `active=(first, last)` for indexed CAS or `qd=True` for unindexed recovery. Add `rotations=True` for sign-fixed rotations and active spin. The callback in `read_many`, `state_map`, or `density_map` runs inside a worker. Return a small derived value to release the large arrays. The auto scheduler estimates in-flight memory and allows a single oversized job to run alone. Shared setup and objects retained by the caller count separately.

The low-level `state_map` and `open_states` APIs return a record and arrays.
For projected results, read `record["nocc"]`. With `rotations=True` the arrays
include `rotation` and `active_spin`. In the JSON-friendly `reader.state`
response the corresponding keys are `occ`, `U` and `B`. With no indexed active
range, request AO traces or supply the correct bounds from the calculation.
For QD omit `active` and use `qd=True` in the low-level functions.
`reader.state` determines the layout from the sidecars. Use
`reader.matrix` for indexed names and `open_states` for the QD AO arrays
`p` and `r`. Treat all leased arrays as read-only. Copy the data you intend
to keep and release mapping-backed views.

## Workbench

**Densities** uses the Parser reader first for saved sources. The selector offers the GBW and recognized QRO, UNO, LOC and NATORBS orbital sets. Select the exact record when several densities or orbital sets exist. Under **Source options** choose the binary reader explicitly to require direct reading, or select an installed ORCA version. Automatic selection can use the existing utility bridge for unsupported formats. Explicit printed sources remain available. The same field engine validates analytical overlap, AO ordering and density checks for both saved routes. The Parser adapter converts the GBW primitive convention and preserves the original AO order. It never derives a density from unverified natural-orbital metadata.

**Orbitals** identifies the orbital set, spin channel and zero-based orbital
index to use in **Densities**. Check that the geometry, basis and state match
before generating the field. A filename in an orbital or molecular viewer
recipe identifies a candidate source. The viewer protocol and surface
readiness JSON describe the view and its inputs. To share the sampled field,
export the CUBE grid as well. Mapping an electrostatic potential requires a
separate matching potential grid.

**Raw data → Binary companion files** offers file summaries, individual states, a bounded 8 × 8 preview with the extrema of the full matrix, and JSON export of the displayed result. Use `reader.matrix` or NPZ for the complete AO array. Workbench requests bind to a parsed job and its revision. Only recognized sibling names are accepted.

See [saved fields](NATIVE_FIELDS.md) for generation and [the density
viewer](DENSITY_VIEWER.md) for imported CUBE grids, signed surfaces and slices.
Inspecting a GBW-family file does not guarantee that the field engine can
evaluate that particular set of orbitals.

## Workbench HTTP API

Use the current parsed job ID and `result_revision`. The API documentation at
`/docs` on the local server describes the payloads. For direct inspection send
JSON to `POST /api/jobs/{job_id}/binary`. Supply exact names returned by the
server. Paths outside the job directory are rejected.

1. Send `{"action":"list"}` to obtain `files`. Use `{"action":"summary","file":"run.densities"}`
   for a listed density file. The summary contains a `source_version` string,
   `matrices`, `states`, `qd`, `nAO` and `active`.
2. For `"action":"state"` send the same `file`, the unmodified `source_version`
   and the integer `mult` and `root` from a state entry. For indexed CAS,
   supply both `first` and `last` to override the detected range. Omit these
   for QD. For `"action":"matrix"` send the exact `name` from `matrices`
   instead of the state selectors. The response includes `shape`, `minimum`,
   `maximum` and `preview`.
3. Include `result_revision` with each action to reject stale jobs. An HTTP
   409 indicates a changed source or job. Reload the current job and request a
   new summary. An HTTP 422 response contains details of a rejected selection
   or unsupported input. Check the request and files before retrying.

To generate a saved field, request `POST /api/jobs/{job_id}/native-wavefunctions`
with `result_revision`. Omit `toolchain_id` for automatic discovery or set it
to `"binary"` for direct reading only. `GET /api/native-tools?discover=false`
lists registered readers without searching for ORCA. Choose one exact source
from `sources`, then send `POST /api/volumes/generate` with `job_id`,
`result_revision`, `source_route="saved"`, the returned `toolchain_id` and
the source's `mo_block_id` and `native_source_id`. These IDs must match.
Choose a `kind` from `available_kinds`. An orbital also needs `channel` and
`orbital_index`. Omit both for density fields. The HTTP generation default
for callers omitting `source_route` remains `printed` for compatibility.
Poll or cancel at `/api/volumes/generations/{task_id}` using GET or DELETE.

## Formats and checks

- The orbital reader supports ptr40 and ptr72 containers, including reversed geometry and basis order. GBW, QRO, UNO, UNSO, LOC, NTO, NATORBS, MP2NAT, UCO and renamed generic containers retain their own vector names. Structural decoding alone does not establish occupation or energy semantics. Ghosts require `allow_ghosts=True` for direct reads. Unknown layouts and incompatible charges are rejected.
- Indexed legacy and current densities use the exact record and channel names. QD recovery requires the original matching GBW, a unique printed window, matching orbital names, root order, occupations, electron and spin traces, and per-atom Mulliken checks. Only the observed unindexed layout with the specified block offsets and 162 additional words is supported. Other unindexed layouts require separate validation. Use `open_states(..., qd=True, check_natorbs=True)` to compare QD natural orbitals against recovered densities when the corresponding files are present.
- `read_cis` and `inspect_cis` support the real restricted singlet TDA profile with one normalized vector per one-based state. `read_companion` handles .opt, .hess, .engrad, .property.txt and _property.txt, including the supported legacy property sections.

## Command line and export

Use `files` for orbital and companion summaries, `matrices` for indexed AO
records and `states` for CAS or QD roots. They stream JSONL, one record per
line, in input or selection order. Files may have different dimensions.
The CLI defaults to four workers. `-j auto` chooses concurrency within the
in-flight memory estimate. `--pending` limits outstanding tasks.

```bash
python -m orca_parser.binary files run.gbw run.cis -j auto --ram-mib 512 --index local.sqlite --stats
python -m orca_parser.binary matrices run.densities --index local.sqlite
python -m orca_parser.binary states run.gbw --index local.sqlite --out states.jsonl
python -m orca_parser.binary states run.gbw --qd --export selected-states
python -m orca_parser.binary.read_gbw run.gbw info
python -m orca_parser.binary.read_densities run.densities list
python -m orca_parser.binary.cis_reader run.cis --state 1 --export state1.npz
python -m orca_parser.binary.companion_reader run.engrad --out gradient.npz
```

These commands illustrate different input profiles. Use the `--qd` example
only on an unindexed QD source. For indexed states use `--active FIRST:LAST`
to request active occupations. Filter by `--mult M --roots I,J:K` using the
actual labels, including both endpoints. For sign-fixed rotations use the
Python API above. Specify `--name` once per exact indexed matrix name.
Use `--help` after each command to see its specific options.

Choose a new `--out` file or a new `--export` directory. Batch array exports
include `index.jsonl` and NPZ files. `files --export` is for orbitals only.
Use `numpy.load(path, allow_pickle=False)` to open NPZ files. Optional
libdeflate compression is selected when available. `ORCA_READER_ZIP=numpy`
selects NumPy compression. `--uncompressed` requires `--export`.

## Persistence and acceleration

SQLite stores summaries keyed by reader version, options and file identity.
Workbench stores `ORCAWorkbench/binary.sqlite` under `LOCALAPPDATA`,
`XDG_CACHE_HOME` or `~/.cache`, in that order of preference. The interactive pool keeps at most four sessions by default, expires idle entries, and retains up to 24 compact JSON results per session, each at most 256 KiB. Exit the reader context to release sessions. On Windows, open sessions pin archived files against writes. Caller-held views can keep mappings alive. Use completed inputs.

The Python reader uses SQLite only when given `index_path`. The CLI uses
`--index`, with `--refresh` to recompute and `--stats` for cache and engine
information on stderr. Do not combine indexing with `--export`, `--fast`,
`--reference` or `--check-natorbs`. Do not share the SQLite file as an export.
Use JSONL or NPZ for exchange and check source paths before distribution.

Build the optional scalar/AVX2 validation kernels with `python -m orca_parser.binary.build_native` from a local workspace, adding `--cc PATH` for GCC, Clang or Zig. The builder publishes a verified library in the per-user ORCAParser cache. `ORCA_READER_NATIVE_DIR` selects a different directory. `ORCA_READER_ENGINE=auto` uses a compatible native library when present, `numpy` forces the portable path and `native` requires acceleration. Set these before importing the reader.

## Troubleshooting

- **Missing NumPy.** Install the `binary` or `workbench` extra with the same
  Python interpreter that launches the command.
- **Files changed or Windows reports a sharing violation.** Let the writer
  finish, close sessions, release array views, then reload the summary. A
  cached identifier must never be reused for a different file generation.
- **No field choice.** Look for the original GBW, matching density files and
  a supported scalar AO record. A summary of a derivative can be available
  even when the selector cannot generate a field from it. Check the exact
  state and consider a complete printed source or a compatible external grid.
- **Unknown layout or failed validation.** Preserve the files and diagnostic.
  Check the original companion set. For an unsupported saved layout, a
  matching ORCA installation may be selected explicitly in Workbench.
- **Native kernel unavailable.** Use `ORCA_READER_ENGINE=numpy` or build with
  `ORCA_READER_ENGINE=auto` and a compatible compiler. Set `native` only after
  the build succeeds.

## Validation

The 3.4 integration was checked against 1,698 archived states from 24 cases
(848 indexed SA and 850 unindexed QD). Occupations, sign-fixed rotations and
active spin matrices matched the stored references exactly. The comparison
also covered 72 companion files and a 100-state CIS input. These are regression
checks for those data and supported profiles. They do not establish support
for every ORCA layout or convergence of a sampled grid.

Run `python -m pytest -q tests/binary` from a source checkout with `.[test]`.
For portable checks set `ORCA_READER_ENGINE=numpy`. Use `native` for a second
run after installing a compatible kernel. The tests use synthetic inputs and
do not need the archived calculations.
