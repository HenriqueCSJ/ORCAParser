"""Bounded, ordered readers for ORCA archives. No calculation or external engine."""

from __future__ import annotations
import os
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from contextlib import contextmanager
from pathlib import Path
import argparse
import json
import sys
import sqlite3
from .orca_schedule import adaptive_map, file_cost, MiB
from .orca_core import require, ids, KINDS
from .orca_io import guard, atomic_output, staged


def ordered_map(fn, items, *, workers=1, pending=None, cost=None, ram_mib=None, report=None):
    """Lazy map. At most pending futures. Input order, backpressure, fail fast on consumption."""
    if workers == "auto":
        yield from adaptive_map(fn, items, pending=pending, cost=cost, ram_mib=ram_mib, report=report)
        return
    if ram_mib is not None:
        raise ValueError("ram_mib requires auto workers")
    if pending is None:
        pending = 2 * workers
    if not isinstance(workers, int) or not isinstance(pending, int) or workers < 1 or pending < 1:
        raise ValueError("workers and pending must be positive integers")
    if workers == 1:
        yield from map(fn, items)
        return
    it = iter(items)
    queue = deque()
    pool = ThreadPoolExecutor(max_workers=min(workers, pending), thread_name_prefix="orca-reader")
    try:
        while True:
            while len(queue) < pending:
                try:
                    item = next(it)
                except StopIteration:
                    break
                queue.append(pool.submit(fn, item))
            if not queue:
                break
            yield queue.popleft().result()
    finally:
        for task in queue:
            task.cancel()
        pool.shutdown(wait=True, cancel_futures=True)


def checked_read(path, *, check=True, allow_ghosts=False, buffered=None, kind=None):
    """Read a GBW-family file and return a GBW with read-only NumPy arrays.

    By default Windows maps the input and POSIX uses a private buffer.
    Pass ``buffered=True`` to avoid retaining the file mapping. A mapped
    view can keep a Windows file pinned until its last reference is gone.
    ``check=False`` skips the coefficient scan. See ``gbw.read`` for the
    format override, ghost policy and validation errors.
    """
    from .gbw import read

    if buffered is None:
        buffered = os.name != "nt"
    return read(
        path,
        kind=kind,
        check=check,
        allow_ghosts=allow_ghosts,
        mapped=not buffered,
        buffered=buffered,
        readonly=True,
    )


def read_many(
    paths, *, workers=1, pending=None, transform=None, ram_mib=None, report=None, on_invalid=None, **options
):
    """Yield GBW records or ``transform(g)`` results in input order.

    Reader options go to ``checked_read``. A positive ``workers`` sets the
    thread count. With ``workers="auto"``, ``ram_mib`` budgets estimated
    in-flight work and ``report`` collects scheduling statistics. A single
    oversized job may run alone. ``pending`` limits outstanding jobs.
    Use a thread-safe transform returning small results to release arrays.

    If supplied, ``on_invalid(path, error)`` replaces a reader ValueError
    with its return value. File changes, I/O errors and callback failures
    propagate. Close a partially consumed iterator to stop pending work.
    """

    def job(path):
        try:
            try:
                g = checked_read(path, **options)
            except ValueError as exc:
                if on_invalid is None:
                    raise
                return on_invalid(path, exc)
            return g if transform is None else transform(g)
        except Exception as exc:
            if hasattr(exc, "add_note"):
                exc.add_note(f"orbital input: {path}")
            raise

    yield from ordered_map(
        job, paths, workers=workers, pending=pending, cost=file_cost, ram_mib=ram_mib, report=report
    )


def orbital_summary(g):
    """Return JSON-compatible layout, dimensions and vector names without coefficient arrays."""
    return dict(
        source=str(g.source.absolute()),
        kind=g.kind,
        profile=g.profile,
        basis_variant=g.basis_variant,
        nAO=g.n,
        channels=len(g.C),
        full_coefficient_scan=g.checked,
        vector_names=list(g.vector_names),
        opaque_trailing_bytes=g.trailing_bytes,
    )


def density_map(
    path,
    fn,
    *,
    workers=1,
    pending=None,
    names=None,
    ram_mib=None,
    report=None,
    with_block=False,
    numbered=False,
):
    """Yield ``fn(name, matrix)`` for checked indexed AO matrices.

    Read in index order or in the requested ``names`` order. ``with_block``
    replaces the name with a Block. ``numbered`` prepends the zero-based
    request position. Keep callbacks thread-safe and release large views.
    Scheduling follows ``read_many``. Consume the iterator to complete the
    final input checks, or close it early to release the guarded source.
    """
    from .density_reader import read_container, checked_matrix

    f = Path(path)
    with guard([f.with_suffix(".densitiesinfo"), f.with_suffix(".densities")]) as validate:
        index = read_container(f, pinned=True)

        def task(item):
            i, name = item
            block = index[name]
            a = block if with_block else name
            matrix = checked_matrix(block)
            return fn(i, a, matrix) if numbered else fn(a, matrix)

        yield from ordered_map(
            task,
            enumerate(index if names is None else names),
            workers=workers,
            pending=pending,
            cost=lambda item: 16 * index[item[1]].n ** 2 + MiB,
            ram_mib=ram_mib,
            report=report,
        )
        validate()


@contextmanager
def _state_source(path, *, qd, active, check_natorbs, rotations=False):
    from .density_reader import read_container, checked_matrix
    from .read_densities import ActiveSpace, trace
    from .qd_density import QD

    f = Path(path).with_suffix(".densities")
    refs = [f, f.with_suffix(".gbw"), f.with_suffix(".out" if qd else ".densitiesinfo")]
    require(not (qd and active is not None), "the QD profile has a fixed active window")
    require(not check_natorbs or qd, "check_natorbs requires QD")
    with guard(refs) as check_files:

        def validate():
            check_files()
            if qd and f.with_suffix(".densitiesinfo").exists():
                from .orca_io import ChangedInput

                raise ChangedInput("density index appeared during QD recovery")

        if qd:
            bundle = QD(f, positional=True)
            g = bundle.g
            for a in (bundle.S, bundle.Ca, bundle.core, bundle.nocc, bundle.starts):
                a.setflags(write=False)
            keys = list(bundle.index)
            if rotations:
                y = bundle.S @ bundle.Ca
                y.setflags(write=False)
        else:
            index = read_container(f, pinned=True)
            g = checked_read(f.with_suffix(".gbw"))
            g.require_state_source()
            keys = [(b.mult, b.root) for b in index.values() if b.mult is not None and b.channel == "p"]
            require(keys and all(b.n == g.n for b in index.values()), "expected matched SA state densities")
            S = g.overlap()
            S.setflags(write=False)
            space = ActiveSpace(g, S, *active) if active is not None else None
            if space is not None:
                for a in (space.indices, space.ca, space.Y, space.core):
                    a.setflags(write=False)
            N = float(g.occ.sum())

        def one(key):
            m, r = key
            if qd:
                rec, arrays = bundle.state(m, r)
                if rotations:
                    from .read_densities import project_qd

                    project_qd(bundle, y, rec, arrays)
                if check_natorbs:
                    bundle.check_natorbs(rec, arrays)
                rec.update(profile=bundle.profile, reference=bundle.out.name)
            else:
                tag = f"Tdens-CAS.mult.{m}.root.{r}."
                p, s = (checked_matrix(index[tag + ch]) for ch in ("p", "r"))
                a, b = trace(p, S), trace(s, S)
                require(abs(a - N) < 1.0e-6 and abs(b - m + 1) < 1.0e-6, f"wrong traces for {tag}")
                rec = dict(profile="indexed CAS", mult=m, root=r, trace_p=a, trace_r=b)
                arrays = dict(p=p, r=s)
                if space is not None:
                    extra = space.project(p, s, rotations=rotations)
                    rec.update(
                        nocc=extra.pop("nocc").tolist(), max_ao_residual=extra.pop("max_ao_residual")
                    )
                    arrays.update(extra)
            if rotations and "active_density" in arrays:
                from .read_densities import validate_rotation

                validate_rotation(rec, arrays)
            rec.update(source=f.name)
            arrays.update(xyz_bohr=g.xyz, Z=g.Z)
            return rec, arrays

        yield keys, one, g.n, validate
        validate()


def state_map(
    path,
    fn,
    *,
    workers=1,
    pending=None,
    qd=False,
    active=None,
    mult=None,
    roots=None,
    check_natorbs=False,
    ram_mib=None,
    report=None,
    rotations=False,
):
    """Yield ``fn(record, arrays)`` for selected states, sharing the metric and GBW.

    The source, projection options and array keys follow ``open_states``.
    Use ``mult`` to filter by multiplicity. Passing ``roots`` also requires
    ``mult`` and preserves the requested root order. Unknown or duplicate
    roots raise ValueError. Otherwise results follow source order.

    Scheduling follows ``read_many``. Callbacks can run concurrently and
    must treat shared input arrays as read-only. Exhaust the iterator for
    final validation, or close it early to release files and worker threads.
    """
    require(roots is None or mult is not None, "specify multiplicity when selecting roots")
    with _state_source(
        path, qd=qd, active=active, check_natorbs=check_natorbs, rotations=rotations
    ) as source:
        keys, read_one, n, _ = source
        if mult is not None:
            keys = [k for k in keys if k[0] == mult]
        if roots is not None:
            request = [(mult, r) for r in roots]
            require(
                len(set(request)) == len(request) and set(request) <= set(keys), "unknown or duplicate root"
            )
            keys = request
        require(keys, "no matching states")

        def task(key):
            return fn(*read_one(key))

        yield from ordered_map(
            task,
            keys,
            workers=workers,
            pending=pending,
            cost=lambda k: 80 * n**2 + 2 * MiB,
            ram_mib=ram_mib,
            report=report,
        )


class _Session:
    """Context-bound random access to the original checked arrays."""

    def __init__(self, keys, read, check):
        from threading import Condition

        self.keys = tuple(keys)
        self._known = frozenset(keys)
        self._read = read
        self._check = check
        self._condition = Condition()
        self._active = 0

    def _request(self, key):
        with self._condition:
            read = self._read
            if read is None:
                raise RuntimeError("closed reader session")
            if key not in self._known:
                raise KeyError(key)
            self._active += 1
        try:
            self._check()
            result = read(key)
            self._check()
            return result
        finally:
            with self._condition:
                self._active -= 1
                if not self._active:
                    self._condition.notify_all()

    def _close(self):
        with self._condition:
            self._read = None
            self._condition.wait_for(lambda: not self._active)
            self._check = None


class _States(_Session):
    """Random access to electron and spin pairs by source multiplicity and root."""
    def state(self, mult, root):
        """Return (record, arrays) for a key in ``session.keys``.

        Geometry and active metadata are copied for the caller. A mapped AO
        array can outlive this session. Unknown keys raise KeyError and a
        request after context exit raises RuntimeError.
        """
        rec, arrays = self._request((mult, root))
        # Keep metadata owned by the caller. Mapped AO arrays are read-only.
        for name in ("Z", "xyz_bohr", "active_indices", "active_density"):
            if name in arrays:
                arrays[name] = arrays[name].copy()
        return rec, arrays


class _Matrices(_Session):
    """Random access to checked AO matrices by exact storage name."""
    def matrix(self, name):
        """Return the checked read-only AO matrix for an exact name in ``keys``.

        Unknown names raise KeyError. A closed session raises RuntimeError.
        """
        return self._request(name)


@contextmanager
def open_matrices(path):
    """Open a context for repeated access to an indexed density container.

    Supply the GBW, density or index path. Iterate ``session.keys`` and
    call ``session.matrix(name)`` for finite, symmetric float64 AO matrices.
    Each request checks source identity. Context exit waits for active
    reads and closes the session. Retained views can keep Windows mappings
    alive. An absent index raises FileNotFoundError.
    """
    from .density_reader import read_container, checked_matrix

    f = Path(path)
    with guard([f.with_suffix(".densitiesinfo"), f.with_suffix(".densities")]) as validate:
        blocks = read_container(f, pinned=True)
        session = _Matrices(blocks, lambda name: checked_matrix(blocks[name]), validate)
        try:
            yield session
        finally:
            session._close()


@contextmanager
def open_states(path, *, qd=False, active=None, check_natorbs=False, rotations=False):
    """Open a reusable context for state-specific electron and spin densities.

    Use the original common-orbital GBW or its same-stem density file.
    ``session.keys`` holds (multiplicity, root) labels as stored. Call
    ``session.state(mult, root)`` for a record with electron and spin traces
    and an array dictionary with AO densities ``p`` and ``r``, atomic numbers
    ``Z`` and coordinates ``xyz_bohr``.

    For indexed CAS, ``active=(first, last)`` selects a zero-based inclusive
    MO window. For the supported unindexed profile, set ``qd=True``, omit
    ``active`` and keep the matching output. ``check_natorbs=True`` adds a
    QD comparison with each selected state's saved natural orbitals.
    With an active space, ``rotations=True`` provides sign-fixed ``rotation``
    columns and ``active_spin`` in the original active basis. Occupations
    are in descending order in ``record["nocc"]``.

    Invalid projections raise ValueError. A detected change raises
    ChangedInput. Context exit waits for active reads and prevents reuse.
    """
    with _state_source(
        path, qd=qd, active=active, check_natorbs=check_natorbs, rotations=rotations
    ) as source:
        keys, read_one, _, validate = source
        session = _States(keys, read_one, validate)
        try:
            yield session
        finally:
            session._close()


def _serialise(row):
    return (json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode(
        "utf8"
    )


def _stream(args, dest, index=None):
    kwargs = dict(workers=args.workers, pending=args.pending, ram_mib=args.ram_mib, report=args.schedule)
    if dest is not None:
        if args.uncompressed:
            from numpy import savez as save
        else:
            from .orca_npz import savez_compressed as save
    if args.action == "files":
        source = None
        if args.buffered and any(
            p.suffix.lower() in (".cis", ".opt", ".engrad", ".hess")
            or p.name.lower().endswith((".property.txt", "_property.txt"))
            for p in args.paths
        ):
            raise ValueError("buffered mode is for orbital files")
        if args.reference:
            from .orbital_checks import parse_output, check_record
            from .gbw import orbital_kind

            kinds = {orbital_kind(f, args.kind) for f in args.paths}
            require(len(kinds) == 1, "one orbital family per text reference")
            require(
                len({Path(f).name for f in args.paths}) == len(args.paths),
                "ambiguous duplicate names for text reference",
            )
            source = parse_output(args.reference, kinds.pop())

        def scan_disk(i, path):
            suffix = path.suffix.lower()
            if (
                suffix == ".cis"
                or suffix in (".hess", ".opt", ".engrad")
                or path.name.lower().endswith((".property.txt", "_property.txt"))
            ):
                if (
                    dest is not None
                    or args.mo is not None
                    or args.channel is not None
                    or args.kind is not None
                    or args.reference
                    or args.fast
                    or args.allow_ghosts
                    or args.buffered
                ):
                    module = "cis_reader" if suffix == ".cis" else "companion_reader"
                    raise ValueError(f"for this file use python -m orca_parser.binary.{module} --help")
                if suffix == ".cis":
                    from .cis_reader import inspect_cis

                    return inspect_cis(path)
                from .companion_reader import summary

                return summary(path)
            g = checked_read(
                path,
                check=not args.fast,
                allow_ghosts=args.allow_ghosts,
                kind=args.kind,
                buffered=True if args.buffered else None,
            )
            rec = orbital_summary(g)
            if args.mo is not None:
                require(min(args.mo) >= 0 and max(args.mo) < g.n, "invalid MO indices")
                rec.update(mo=args.mo)
            if args.channel is not None:
                require(0 <= args.channel < len(g.C), "invalid channel")
            channels = list(range(len(g.C))) if args.channel is None else [args.channel]
            if args.mo is not None:
                rec["selected_channels"] = channels
                for vec, k in zip((g.occ, g.energy), g.vector_names):
                    rec[k] = vec[channels][:, args.mo].tolist()
            check = None
            if source is not None:
                require(g.source.name in source, "filename absent from text reference")
                check = check_record(g, source[g.source.name])
                check["output"] = args.reference.name
                rec["comparison"] = check
            if dest is not None:
                # Sequence numbers avoid basename and case-folding collisions.
                rec["npz"] = f"file_{i:06d}.npz"
                with (dest / rec["npz"]).open("xb") as out:
                    g.save(
                        out,
                        args.mo,
                        args.channel,
                        occupation_check=check if g.kind == "natorbs" else None,
                        compressed=not args.uncompressed,
                    )
            return rec

        options = ["files", args.mo, args.channel, args.kind, args.allow_ghosts]

        def scan(item):
            i, path = item
            try:
                if index is not None:
                    rec = index.get([path], options, lambda: scan_disk(i, path))
                else:
                    rec = scan_disk(i, path)
                return dict(rec, index=i)
            except Exception as exc:
                raise ValueError(f"input {i} ({path}): {exc}") from exc

        def cost(item):
            return file_cost(item[1])

        if index is None or index.refresh:
            yield from ordered_map(scan, enumerate(args.paths), cost=cost, **kwargs)
            return
        # Batch SQLite access in the coordinator. Only misses start workers.
        for start in range(0, len(args.paths), 64):
            group = args.paths[start : start + 64]
            hits = index.file_hits(group, options)
            misses = [(start + i, p) for i, p in enumerate(group) if i not in hits]
            if not hits:
                yield from ordered_map(scan, misses, cost=cost, **kwargs)
                continue
            from contextlib import closing

            with closing(ordered_map(scan, misses, cost=cost, **kwargs)) as remaining:
                for i in range(len(group)):
                    if i in hits:
                        yield dict(hits[i], index=start + i)
                    else:
                        yield next(remaining)
    elif args.action == "matrices":

        def inspect(i, block, M):
            rec = dict(
                source=str(args.path.with_suffix(".densities").absolute()),
                name=block.name,
                nAO=len(M),
                offset=block.offset,
                channel=block.channel,
                mult=block.mult,
                root=block.root,
                minimum=float(M.min()),
                maximum=float(M.max()),
                index=i,
            )
            if dest is not None:
                rec["npz"] = f"matrix_{i:06d}.npz"
                with (dest / rec["npz"]).open("xb") as out:
                    save(out, source=rec["source"], name=rec["name"], matrix=M)
            return rec

        yield from density_map(
            args.path, inspect, names=args.names, with_block=True, numbered=True, **kwargs
        )
    else:

        def state(rec, arrays):
            if dest is not None:
                name = f"mult_{rec['mult']}_root_{rec['root']}.npz"
                with (dest / name).open("xb") as out:
                    save(out, **rec, **arrays)
                rec["npz"] = name
            return rec

        active = None
        if args.active:
            active = tuple(map(int, args.active.split(":")))
            require(len(active) == 2, "use --active FIRST:LAST")
        yield from state_map(
            args.path,
            state,
            active=active,
            mult=args.mult,
            roots=args.roots,
            qd=args.qd,
            check_natorbs=args.check_natorbs,
            **kwargs,
        )


def _records(args, dest, index):
    if index is None or args.action == "files":
        yield from _stream(args, dest, index)
    else:
        from contextlib import closing

        path = args.path.with_suffix(".densities")
        qd = getattr(args, "qd", False)
        if qd:
            require(
                not path.with_suffix(".densitiesinfo").exists(), "QD recovery requires an unindexed source"
            )
        paths = [path, path.with_suffix(".out" if qd else ".densitiesinfo")]
        if args.action == "states":
            paths.append(path.with_suffix(".gbw"))
        options = [args.action, qd] + [getattr(args, k, None) for k in ("mult", "roots", "active", "names")]

        def compute():
            with closing(_stream(args, dest)) as stream:
                return list(stream)

        # An existing unfiltered summary also serves arbitrary subsets in the
        # same order and with identical validation to the direct source reader.
        all_rows = [args.action, qd, None, None, getattr(args, "active", None), None]

        def choose(rows):
            if args.action == "matrices":
                by_name = {x["name"]: x for x in rows}
                return [dict(by_name[name], index=i) for i, name in enumerate(args.names)]
            if args.mult is not None:
                rows = [r for r in rows if r["mult"] == args.mult]
            if args.roots is not None:
                require(args.mult is not None, "specify multiplicity when selecting roots")
                available = {r["root"]: r for r in rows}
                require(
                    len(set(args.roots)) == len(args.roots) and set(args.roots) <= set(available),
                    "unknown or duplicate root",
                )
                rows = [available[i] for i in args.roots]
            require(rows, "no matching states")
            return rows

        yield from index.get(
            paths,
            options,
            compute,
            superset=all_rows if options != all_rows else None,
            select=choose,
            jsonl=True,
        )


def run(args):
    """Validate batch options, close the optional SQLite index and report runtime statistics."""
    from contextlib import nullcontext
    from .orca_index import SummaryIndex

    if args.refresh and not args.index:
        raise ValueError("--refresh needs --index")
    if args.index and (
        args.export
        or getattr(args, "fast", False)
        or getattr(args, "reference", None)
        or getattr(args, "check_natorbs", False)
    ):
        raise ValueError("--index excludes --export, --fast, --reference and --check-natorbs")
    if args.index and args.out and args.index.absolute() == args.out.absolute():
        raise ValueError("choose different paths for the index and JSONL")
    if args.ram_mib is not None and (args.workers != "auto" or args.ram_mib < 1):
        raise ValueError("--ram-mib requires -j auto and a positive budget")
    if args.pending is not None and args.pending < 1:
        raise ValueError("--pending must be positive")
    args.schedule = {}
    with SummaryIndex(args.index, refresh=args.refresh) if args.index else nullcontext() as index:
        code = _run(args, index)
        if args.stats:
            engine = (
                "index"
                if index and not index.misses
                else getattr(sys.modules.get(__package__ + ".orca_kernels"), "ENGINE", "python")
            )
            print(
                json.dumps(
                    dict(
                        engine=engine,
                        requested=args.workers,
                        schedule=args.schedule,
                        cache=index.stats() if index else None,
                    )
                ),
                file=sys.stderr,
            )
        return code


def _run(args, index):
    """Only the coordinator writes JSONL. An exception discards all staged output."""
    if args.uncompressed and not args.export:
        raise ValueError("--uncompressed requires --export")
    if args.action == "files" and args.fast and (args.export or args.reference):
        raise ValueError("--fast is metadata only")
    if args.action != "files":
        require(
            args.path.suffix.lower() in (".gbw", ".densities", ".densitiesinfo"),
            "expected a GBW or density path",
        )

    def emit(out, dest=None):
        status = 0
        from contextlib import closing

        with closing(_records(args, dest, index)) as records:
            for rec in records:
                if isinstance(rec, bytes):
                    out.write(rec)
                    continue
                out.write(_serialise(rec))
                if not rec.get("comparison", {}).get("ok", True):
                    status = 2
        return status

    if args.export:
        with staged(args.export, directory=True) as tmp:
            tmp.mkdir()
            with (tmp / "index.jsonl").open("xb") as dest:
                result = emit(dest, tmp)
        return result
    if args.out:
        with atomic_output(args.out) as dest:
            result = emit(dest)
        return result
    return emit(sys.stdout.buffer)


def workers_arg(value):
    """Accept the adaptive scheduler name or a positive count of reader threads."""
    if value == "auto":
        return value
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("choose auto or a positive thread count")
    return number


def main():
    """Parse the binary batch command and return its exit status."""
    parser = argparse.ArgumentParser(
        prog="python -m orca_parser.binary",
        description="Read completed ORCA files directly. Write one JSON object per line in input order.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples\n"
            "  %(prog)s files run.gbw run.cis run.hess -j auto --ram-mib 512\n"
            "  %(prog)s matrices run.densities --index summaries.sqlite\n"
            "  %(prog)s states run.gbw --mult 3 --roots 0,2 --out states.jsonl\n"
            "  %(prog)s states run.gbw --qd --export qd-states\n\n"
            "Use a command with --help for its inputs and selection rules.\n"
            "Read the offline guide with python -m orca_parser.manual binary.\n"
            "Single-file readers and optional acceleration\n"
            "  %(prog)s.read_gbw --help\n"
            "  %(prog)s.read_densities --help\n"
            "  %(prog)s.cis_reader --help\n"
            "  %(prog)s.companion_reader --help\n"
            "  %(prog)s.build_native --help"
        ),
    )
    commands = parser.add_subparsers(dest="action", required=True)
    for label, description in (
        ("files", "Summarize orbital, CIS and companion files or export orbital arrays."),
        ("matrices", "Read named AO matrices from an indexed density container."),
        ("states", "Read indexed CAS density pairs or recover unindexed QD-NEVPT2 states."),
    ):
        c = commands.add_parser(label, help=description, description=description)
        c.add_argument(
            "-j",
            "--workers",
            type=workers_arg,
            default=4,
            metavar="N|auto",
            help="Use N reader threads (default 4) or adapt to available resources with auto.",
        )
        c.add_argument(
            "--pending", type=int, help="Limit in-flight tasks (default twice the worker count)."
        )
        c.add_argument(
            "--ram-mib",
            type=int,
            help="Set the estimated memory budget in MiB with -j auto. An oversized job runs alone.",
        )
        c.add_argument(
            "--index",
            type=Path,
            help="Cache verified summaries in SQLite. Excludes exports, fast scans and reference checks.",
        )
        c.add_argument(
            "--refresh", action="store_true", help="Recompute the selected summaries in --index."
        )
        c.add_argument(
            "--stats",
            action="store_true",
            help="Write engine, scheduler and cache statistics as JSON to stderr.",
        )
        target = c.add_mutually_exclusive_group()
        target.add_argument("--out", type=Path, help="Write a new JSONL file (default stdout).")
        target.add_argument(
            "--export", type=Path, help="Create a directory with one NPZ per record and index.jsonl."
        )
        c.add_argument("--uncompressed", action="store_true", help="Skip NPZ compression with --export.")
        if label == "files":
            c.add_argument(
                "paths",
                type=Path,
                nargs="+",
                help="GBW-family, .cis, .opt, .hess, .engrad, .property.txt or _property.txt files. "
                "Only orbital files support --export and the orbital options below.",
            )
            c.add_argument(
                "--fast",
                action="store_true",
                help="Skip the full coefficient scan for metadata only. Excludes --export, --index and --reference.",
            )
            c.add_argument(
                "--allow-ghosts", action="store_true", help="Accept ghost centers with zero nuclear charge."
            )
            c.add_argument(
                "--mo", type=ids, help="Select zero-based MO indices and inclusive ranges, e.g. 0,2:7."
            )
            c.add_argument(
                "--channel", type=int, help="Select 0 for spatial or alpha, 1 for beta (default all)."
            )
            c.add_argument(
                "--buffered",
                action="store_true",
                help="Read coefficients into private memory without a file mapping.",
            )
            c.add_argument(
                "--kind",
                choices=KINDS,
                metavar="FAMILY",
                help="Override suffix-based orbital semantics. Choose from " + ", ".join(KINDS) + ".",
            )
            c.add_argument(
                "--reference",
                type=Path,
                help="Check one family (NTO, QRO or QD .natorbs) against a shared ORCA .out by filename.",
            )
        elif label == "matrices":
            c.add_argument(
                "path",
                type=Path,
                help="Path to .densities, .densitiesinfo or .gbw identifying a matching density and index pair.",
            )
            c.add_argument(
                "--name",
                dest="names",
                action="append",
                metavar="NAME",
                help="Select an exact index name. Repeat to set the order (default all).",
            )
        else:
            c.add_argument(
                "path",
                type=Path,
                help="Path to .gbw, .densities or .densitiesinfo. Keep the GBW, density and index together for CAS.",
            )
            c.add_argument("--mult", type=int, help="Filter by spin multiplicity (default all).")
            c.add_argument(
                "--roots",
                type=ids,
                help="With --mult, select source root numbers or inclusive ranges, e.g. 0,2:4.",
            )
            c.add_argument(
                "--active",
                metavar="FIRST:LAST",
                help="Project indexed CAS densities onto this zero-based inclusive MO range to obtain occupations. Omit for AO traces only.",
            )
            c.add_argument(
                "--qd",
                action="store_true",
                help="Recover supported unindexed QD-NEVPT2 states using the original GBW and matching .out. Omit --active because the output defines the window.",
            )
            c.add_argument(
                "--check-natorbs",
                action="store_true",
                help="With --qd, compare recovered rotations against matching .natorbs files. Excludes --index.",
            )
    return run(parser.parse_args())


def cli():
    """Run the batch CLI with one BLAS thread per worker and concise input errors."""
    # Only a CLI process owns BLAS settings.
    for name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        sys.exit("ORCA batch: " + str(exc))


if __name__ == "__main__":
    cli()
