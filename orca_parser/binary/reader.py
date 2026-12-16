"""Application API for independent, read-only ORCA files and sessions."""

from contextlib import contextmanager
import json
from pathlib import Path
import re
import stat

from . import orca_batch as batch
from .orca_core import KINDS, __version__, require
from .orca_index import SummaryIndex
from .orca_io import ChangedInput, identity
from .sessions import SessionPool

_DENSITY = {".densities", ".densitiesinfo"}
_SUFFIXES = {
    ".cis",
    ".hess",
    ".opt",
    ".engrad",
    ".property.txt",
    "_property.txt",
    ".densities",
    *(f".{kind}" for kind in KINDS if kind != "generic"),
}
_DERIVED = re.compile(
    r"\.(?:[st]\d+\.nto|mult\.\d+\.(?:i?root)\.\d+\.[\w.-]+\.natorbs|"
    r"(?:qro|uno|unso|nto|natorbs|loc|mp2nat|uco)\.gbw)",
    re.I,
)


def companions(output):
    """Identify siblings of one output without interpreting its name as a glob."""
    output = Path(output)
    stem = output.stem
    return sorted(
        path.name
        for path in output.parent.iterdir()
        if _matches(stem, path.name) and path.is_file() and not path.is_symlink()
    )


def _matches(stem, name):
    if not name or not name.startswith(stem) or "/" in name or "\\" in name:
        return False
    suffix = name[len(stem) :].lower()
    return suffix in _SUFFIXES or bool(_DERIVED.fullmatch(suffix))


def _field_derivatives(output):
    from .gbw import orbital_kind
    from .wavefunctions import FIELD_ORBITALS

    return [
        output.parent / name
        for name in companions(output)
        if orbital_kind(name) in FIELD_ORBITALS - {"gbw"}
    ]


def _stamp(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular companion file: {path.name}")
    return identity(info)


def source_version(path):
    """Return an opaque identity string for a file or density source group.

    For density files this includes the presence and identities of the
    container, index, GBW and output. A new index invalidates QD recovery.
    """
    path = Path(path)
    if path.suffix.lower() in _DENSITY:
        paths = [path.with_suffix(s) for s in (".densities", ".densitiesinfo", ".gbw", ".out")]
    else:
        paths = [path]
    return json.dumps([_stamp(p) for p in paths], separators=(",", ":"))


def _match(path, version):
    if source_version(path) != version:
        raise ChangedInput(f"{path.name} or a companion changed. Reload its summary.")


def _state_record(record, arrays):
    data = dict(record)
    if "rotation" in arrays:
        data.update(
            active_indices=arrays["active_indices"].tolist(),
            occ=record["nocc"],
            U=arrays["rotation"].tolist(),
            B=arrays["active_spin"].tolist(),
        )
    return data


def _density_menu(path, qd):
    from .density_reader import read_container
    from .orbital_checks import active_range

    output = path.with_suffix(".out")
    if qd:
        from .qd_density import QD

        bundle = QD(path, positional=True)
        keys = list(bundle.index)
        names = []
        active = [int(bundle.indices[0]), int(bundle.indices[-1])]
        dimension = bundle.g.n
    else:
        blocks = read_container(path)
        names = list(blocks)
        dimension = next(iter(blocks.values())).n
        keys = [(b.mult, b.root) for b in blocks.values() if b.mult is not None and b.channel == "p"]
        active = None
        if keys and output.is_file():
            try:
                active = list(active_range(output))
            except ValueError:
                # The AO pairs can still be read without a projection.
                pass
    return dict(
        kind="densities",
        nAO=dimension,
        matrices=names,
        qd=qd,
        active=active,
        states=[dict(mult=m, root=r) for m, r in keys],
    )


class BinaryReader:
    """Read completed ORCA files and reuse bounded, checked sessions.

    Create with ``orca_parser.open_reader("binary")``. An optional local
    ``index_path`` enables SQLite summaries across runs. Positive ``capacity``
    and ``idle_seconds`` control the number of shared open sessions and idle
    expiry. Each session retains at most 24 JSON results up to 256 KiB each.
    Concurrent requests for the same session serialize. When every slot is
    in use, a new session waits for an available slot.

    Use as a context manager. Invalid formats or selections raise ValueError
    or KeyError. I/O failures propagate as OSError, including ChangedInput for
    detected source changes. Reload the summary before retrying a stale read.
    """

    def __init__(self, *, index_path=None, capacity=4, idle_seconds=90):
        self.index_path = Path(index_path) if index_path is not None else None
        self._sessions = SessionPool(capacity, idle_seconds)
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """Stop admitting session requests, wait for active sessions and release them.

        Repeated calls are safe. Caller-held array views may keep input files
        mapped after close. The SQLite index remains on disk for future readers.
        """
        self._closed = True
        self._sessions.close()

    def _indexed(self, paths, options, compute):
        if self._closed:
            raise RuntimeError("Closed binary reader.")
        if self.index_path is None:
            return compute()
        # Commit complete summaries at the request boundary. Never persist AO data.
        self.index_path.parent.mkdir(exist_ok=True, parents=True)
        with SummaryIndex(self.index_path) as cache:
            return cache.get(paths, options, compute)

    def read(self, path, **options):
        """Dispatch by filename and return the typed record or density menu.

        GBW-family files use ``checked_read``, CIS files yield a lazy CISIndex
        and supported text or OPT companions yield a Companion. Density paths
        return ``summary(path)``. Options are passed to the selected reader.
        Use ``summary`` for JSON or ``matrix`` for a complete named AO array.
        """
        if self._closed:
            raise RuntimeError("Closed binary reader.")
        path = Path(path)
        if path.suffix.lower() in _DENSITY:
            return self.summary(path, **options)
        if path.suffix.lower() == ".cis":
            from .cis_reader import read_cis

            return read_cis(path, **options)
        from .companion_reader import supports, read

        if supports(path):
            return read(path, **options)
        return batch.checked_read(path, **options)

    def summary(self, path):
        """Return JSON-compatible metadata with an opaque ``source_version``.

        Indexed densities list exact matrix names and multiplicity/root pairs
        without reading AO blocks. Unindexed QD recovery checks the matching
        GBW, output and active matrices. An indexed CAS menu may have no
        unambiguous ``active`` range. Pass the version to ``state`` or ``matrix``
        to reject selections made before a source or companion change.
        """
        path = Path(path).absolute()
        version = source_version(path)
        suffix = path.suffix.lower()
        inputs = [path]
        options = ["summary-v1"]
        if suffix in _DENSITY:
            path = path.with_suffix(".densities")
            qd = not path.with_suffix(".densitiesinfo").is_file()
            inputs = [path, path.with_suffix(".out" if qd else ".densitiesinfo")]
            if qd:
                inputs.append(path.with_suffix(".gbw"))
            elif path.with_suffix(".out").is_file():
                inputs.append(path.with_suffix(".out"))
            options.append(qd)

            def compute():
                return _density_menu(path, qd)
        else:

            def compute():
                from .companion_reader import supports, summary

                if supports(path):
                    return summary(path)
                if suffix == ".cis":
                    from .cis_reader import inspect_cis

                    return inspect_cis(path)
                return batch.orbital_summary(batch.checked_read(path, allow_ghosts=True))

        result = self._indexed(inputs, options, compute)
        _match(path, version)
        return dict(result, source=path.name, reader_version=__version__, source_version=version)

    @contextmanager
    def _session(self, path, version, *, matrices=False, active=None, rotations=True):
        path = Path(path).absolute().with_suffix(".densities")
        if version is None:
            version = source_version(path)
        qd = not path.with_suffix(".densitiesinfo").is_file()
        key = (path, version, matrices, active, rotations)

        def opener():
            if matrices:
                return batch.open_matrices(path)
            return batch.open_states(path, active=active, qd=qd, rotations=rotations)

        with self._sessions.acquire(key, opener, lambda: _match(path, version)) as slot:
            yield slot

    def state(self, path, mult, root, *, active=None, version=None):
        """Return a JSON-compatible state for a source multiplicity and root.

        Use the labels in the density menu without renumbering. For indexed
        CAS, omit ``active`` for AO metric traces only or pass zero-based,
        inclusive (first, last) MO indices for projection. QD uses the printed
        window and requires ``active=None``. Projected records include descending
        occupations ``occ``, sign-fixed eigenvectors as columns of ``U`` and the
        spin matrix ``B`` in the original active basis. Supply the summary's
        ``source_version`` as ``version`` for stale-input detection.
        """
        require(type(mult) is int and type(root) is int and mult > 0 and root >= 0, "Invalid state key.")
        if active is not None:
            active = tuple(active)
            require(
                len(active) == 2 and all(type(i) is int for i in active) and 0 <= active[0] <= active[1],
                "Expected inclusive first and last active MO indices.",
            )
        with self._session(path, version, active=active) as slot:
            return slot.json_result((mult, root), lambda: _state_record(*slot.session.state(mult, root)))

    def matrix(self, path, name, *, version=None):
        """Read a finite, symmetric float64 AO matrix by exact indexed name.

        Use ``version=menu["source_version"]`` for an earlier selection. An
        unknown name raises KeyError. The read-only array can retain a file
        mapping on Windows. Use ``open_states(..., qd=True)`` for unindexed QD.
        """
        with self._session(path, version, matrices=True) as slot:
            return slot.session.matrix(name)

    def wavefunction(self, path, **options):
        """Return Parser field records with NumPy arrays, without ORCA utilities.

        Pass a supported orbital path or a density path with ``density_names``
        from ``wavefunction_sources``. The first selected density is primary.
        The data preserve AO order and coordinates in bohr. Release any array
        views to allow mapped sources to close.
        """
        from .wavefunctions import read_wavefunction

        if self._closed:
            raise RuntimeError("Closed binary reader.")
        return read_wavefunction(self, path, **options)

    def wavefunction_inventory(self, output):
        """Version all files that can change the list or meaning of field sources."""
        path = Path(output)
        return (
            path,
            _stamp(path),
            source_version(path.with_suffix(".densities")),
            tuple((p.name, _stamp(p)) for p in _field_derivatives(path)),
        )

    def wavefunction_sources(self, output):
        """List orbital sets, scalar AO density choices and discovery diagnostics.

        The matching parent GBW is required. Optional orbital derivatives are
        inspected in parallel. A full coefficient scan runs on selection.
        Pass the returned density names verbatim to ``wavefunction``.
        """
        from .wavefunctions import density_records

        path = Path(output)
        gbw = path.with_suffix(".gbw")
        base = self.summary(gbw)
        require(base["kind"] == "gbw", "Expected an original GBW for this output.")
        density = path.with_suffix(".densities")
        records, diagnostics = [], []
        if density.is_file():
            try:
                menu = self.summary(density)
                require(menu["nAO"] == base["nAO"], "GBW and density dimensions differ.")
                records = density_records(menu)
            except ValueError as exc:
                diagnostics.append(str(exc))
        orbitals = [base]
        # Large calculations can produce hundreds of derivatives. Check the
        # complete coefficient payload only when a field is requested.
        for row in batch.read_many(
            _field_derivatives(path),
            transform=batch.orbital_summary,
            workers="auto",
            pending=4,
            check=False,
            ram_mib=128,
            on_invalid=lambda file, error: {"error": f"{file.name}: {error}"},
        ):
            if "error" in row:
                diagnostics.append(row["error"])
                continue
            row["source"] = Path(row["source"]).name
            orbitals.append(row)
        return dict(orbitals=orbitals, densities=records, diagnostics=diagnostics)

    def inspect(
        self,
        output,
        *,
        action,
        file=None,
        source_version=None,
        mult=None,
        root=None,
        first=None,
        last=None,
        name=None,
    ):
        """Return a portable result for one companion of a parsed output.

        Use ``action="list"`` for names and ``"summary"`` with one exact ``file``.
        For a ``.densities`` selection, reuse the summary's ``source_version``.
        A ``"state"`` request takes ``mult`` and ``root`` and uses the detected window
        unless both inclusive zero-based MO bounds are supplied for indexed CAS.
        A ``"matrix"`` request takes the exact ``name`` and returns the full shape
        and extrema with at most the leading 8 by 8 entries. Use ``matrix`` for
        the complete array. A stale selection raises ChangedInput.
        """
        if self._closed:
            raise RuntimeError("Closed binary reader.")
        if action == "list":
            return {"files": companions(output)}
        require(_matches(Path(output).stem, file), "Choose a companion of this calculation.")
        path = Path(output).parent / file
        if action == "summary":
            return self.summary(path)
        require(path.suffix.lower() == ".densities" and source_version, "Select a density summary first.")
        _match(path, source_version)
        if action == "state":
            active = None
            if first is not None or last is not None:
                active = (first, last)
            elif path.with_suffix(".densitiesinfo").is_file():
                active = self.summary(path)["active"]
            return self.state(path, mult, root, active=active, version=source_version)
        require(action == "matrix" and name, "Choose an indexed matrix.")
        matrix = self.matrix(path, name, version=source_version)
        result = dict(
            source=file,
            name=name,
            shape=list(matrix.shape),
            minimum=float(matrix.min()),
            maximum=float(matrix.max()),
            preview=matrix[:8, :8].tolist(),
        )
        _match(path, source_version)
        return result
