# ORCA binary reader 3.4

Install with `pip install -e ".[binary]"` for the standalone library or `pip install -e ".[workbench]"` for the complete application. Python 3.10+ and NumPy are sufficient for direct reads. The `binary` plugin registers a reader factory independently of the text section registry. Ordinary output parsing records the presence of saved wavefunctions. Opening a binary source is a separate operation, so a text parse can run without NumPy or a full scan of nearby binaries.

## Open one calculation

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

## Workbench

**Densities** uses the Parser reader first for saved sources. The selector offers the GBW and recognized QRO, UNO, LOC and NATORBS orbital sets. Select the exact record when several densities or orbital sets exist. Under **Source options** choose the binary reader explicitly to require direct reading, or select an installed ORCA version. Automatic selection can use the existing utility bridge for unsupported formats. Explicit printed sources remain available. The same field engine validates analytical overlap, AO ordering and density checks for both saved routes. The Parser adapter converts the GBW primitive convention and preserves the original AO order. It never derives a density from unverified natural-orbital metadata.

**Raw → Binary companion files** offers file summaries, individual states, a bounded 8 × 8 preview with the extrema of the full matrix, and JSON export of the displayed result. Use `reader.matrix` or NPZ for the complete AO array. Workbench requests bind to a parsed job and its revision. Only recognized sibling names are accepted.

## Formats and checks

- The orbital reader supports ptr40 and ptr72 containers, including reversed geometry and basis order. GBW, QRO, UNO, UNSO, LOC, NTO, NATORBS, MP2NAT, UCO and renamed generic containers retain their own vector names. Structural decoding alone does not establish occupation or energy semantics. Ghosts require `allow_ghosts=True` for direct reads. Unknown layouts and incompatible charges are rejected.
- Indexed legacy and current densities use the exact record and channel names. QD recovery requires the original matching GBW, a unique printed window, matching orbital names, root order, occupations, electron and spin traces, and per-atom Mulliken checks. Only the observed unindexed layout with the specified block offsets and 162 additional words is supported. Other unindexed layouts require separate validation. Use `check_natorbs=True` to compare available QD natural orbitals against recovered densities.
- `read_cis` and `inspect_cis` support the real restricted singlet TDA profile with one normalized vector per one-based state. `read_companion` handles .opt, .hess, .engrad, .property.txt and _property.txt, including the supported legacy property sections.

## Persistence, speed and export

SQLite stores summaries keyed by reader version, options and file identity. Workbench uses the local user cache under `ORCAWorkbench/binary.sqlite`. The interactive pool keeps at most four sessions by default, expires idle entries, and retains up to 24 compact JSON results per session, each at most 256 KiB. Exit the reader context to release sessions. On Windows, open sessions pin archived files against writes. Caller-held views can keep mappings alive. Use completed inputs.

```text
python -m orca_parser.binary files run.gbw run.cis -j auto --ram-mib 512 --index local.sqlite --stats
python -m orca_parser.binary matrices run.densities --index local.sqlite
python -m orca_parser.binary states run.gbw --index local.sqlite --out states.jsonl
python -m orca_parser.binary states run.gbw --qd --export selected-states
python -m orca_parser.binary.read_gbw --help
python -m orca_parser.binary.read_densities --help
python -m orca_parser.binary.cis_reader --help
python -m orca_parser.binary.companion_reader --help
```

Use new destinations for JSONL and NPZ. Use `--refresh` to rebuild a summary. NPZ exports store the arrays and support `numpy.load(..., allow_pickle=False)`. Optional libdeflate compression is selected when available. `ORCA_READER_ZIP=numpy` selects NumPy compression.

Build the optional scalar/AVX2 validation kernels with `python -m orca_parser.binary.build_native` from a local workspace, adding `--cc PATH` for GCC, Clang or Zig. The builder publishes a verified library in the per-user ORCAParser cache. `ORCA_READER_NATIVE_DIR` selects a different directory. `ORCA_READER_ENGINE=auto` uses a compatible native library when present, `numpy` forces the portable path and `native` requires acceleration. Set these before importing the reader. Run `python -m pytest -q tests/binary` with the test dependencies to exercise both the library and the Workbench bridge.
