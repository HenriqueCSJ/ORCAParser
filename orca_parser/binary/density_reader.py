"""Read-only decoder for real, square ORCA 6.1 indexed .densities[info].

Observed on CAS, DFT, LED and TDDFT files. This is a deliberately narrow format
profile, not a claim about other ORCA versions, methods, or complex matrices.
Offsets are in bytes. Names and integer metadata are cross-checked. Strings
are NUL-terminated, with arbitrary bytes in the unused tails of the buffers.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from .orca_io import stable_open, pread_exact, identity, ChangedInput
import os
from pathlib import Path
import re
import struct
import numpy as np

_HEADER = struct.Struct("<I512s")
_RECORD = struct.Struct("<512sqqiiiB12i72x")
_LEGACY = struct.Struct("<512sqiiiB12i72x")
_STATE = re.compile(r"Tdens-CAS\.mult\.([1-9]\d*)\.root\.(\d+)\.([pr])")


def _string(buf: bytes) -> str:
    data, sep, _ = buf.partition(b"\0")
    if not sep or not data:
        raise ValueError("Invalid density index string")
    return data.decode("ascii")


class _Store:
    """One source per validated index. No shared seek cursor."""

    def __init__(self, f, stamp, path, pinned):
        self.stamp, self.path, self.pinned = stamp, path, pinned
        if not pinned:
            return
        if os.name == "nt":
            self.mapping = np.memmap(f, mode="r", dtype="u1", shape=(stamp[2],))
        else:
            self.mapping = None
            self._f = os.fdopen(os.dup(f.fileno()), "rb", buffering=0)

    def __del__(self):
        if hasattr(self, "_f"):
            self._f.close()

    def read(self, offset, n):
        """Read one n by n AO block at a byte offset, validating the stored file identity."""
        if not self.pinned:
            with stable_open(self.path, self.stamp) as (f, _, check):
                if os.name == "nt":
                    return np.memmap(f, mode="r", dtype="<f8", offset=offset, shape=(n, n))
                buf = pread_exact(f, offset, 8 * n * n)
                return np.frombuffer(buf, dtype="<f8").reshape(n, n)
        if self.mapping is not None:
            return np.ndarray((n, n), "<f8", self.mapping, offset)
        if identity(self.path.stat()) != self.stamp:
            raise ChangedInput(f"density source changed: {self.path}")
        data = pread_exact(self._f, offset, 8 * n * n)
        if identity(os.fstat(self._f.fileno())) != self.stamp:
            raise ChangedInput(f"density changed during positional read: {self.path}")
        return np.frombuffer(data, dtype="<f8").reshape(n, n)


@dataclass(frozen=True)
class Block:
    """One indexed matrix descriptor with byte offset and AO dimension ``n``.

    ``name`` is the exact on-disk label. ``mult`` and ``root`` identify
    state-specific records. Global records have no state key. Auxiliary
    records retain their original identity and require separate interpretation.
    """
    path: Path
    name: str
    offset: int
    n: int
    channel: str
    mult: int | None
    root: int | None
    family: int = 2
    code: int = 0
    scf_mult: int | None = None

    _store: _Store | None = field(default=None, repr=False, compare=False)

    def matrix(self) -> np.ndarray:
        """Read the raw [n, n] float64 matrix in stored AO order.

        The returned array is read-only and may retain a Windows file mapping.
        For finite-value and symmetry checks use ``checked_matrix(block)``.
        """
        if self._store is not None:
            return self._store.read(self.offset, self.n)
        return np.memmap(self.path, mode="r", dtype="<f8", offset=self.offset, shape=(self.n, self.n))

    def trace(self, overlap: np.ndarray) -> float:
        """Compute Tr(D S) using a matching AO overlap matrix S.

        For electron and spin density records this gives the electron count
        and alpha-minus-beta count, respectively. Wrong dimensions raise ValueError.
        """
        if overlap.shape != (self.n, self.n):
            raise ValueError("Wrong AO metric dimensions")
        return float(np.einsum("ij,ji->", self.matrix(), overlap))


def read_container(path: str | Path, *, pinned=False) -> dict[str, Block]:
    """Index the matching .densities and .densitiesinfo files by exact record name.

    Pass either file or the same-stem .gbw path. Values are lazy Block
    descriptors in file order. Metadata, byte ranges and channel combinations
    are validated before matrix access. A missing index raises FileNotFoundError
    and an unsupported layout raises ValueError. Use ``open_states(path, qd=True)``
    for the supported unindexed QD layout.

    By default reads reopen the data file against the observed identity.
    ``pinned=True`` retains a shared descriptor or mapping through the blocks.
    Use ``open_matrices`` to bound the lifetime of a guarded session.
    """
    path = Path(path).absolute()
    if path.suffix.lower() not in {".gbw", ".densities", ".densitiesinfo"}:
        raise ValueError("Expected a .gbw, .densities or .densitiesinfo path")
    data = path.with_suffix(".densities")
    info = path.with_suffix(".densitiesinfo")
    if not info.is_file():
        raise FileNotFoundError(f"Missing {info.name}. Only the documented QD layout accepts --qd.")
    with stable_open(info) as (src, istat, _), stable_open(data) as (stream, dstat, _):
        if istat[2] < _HEADER.size:
            raise ValueError("Truncated density header")
        count, raw_stem = _HEADER.unpack(src.read(_HEADER.size))
        stem = _string(raw_stem)
        if stem != path.stem:
            raise ValueError(f"Density index stem mismatch: {stem!r} vs {path.stem!r}")
        record = _LEGACY if istat[2] == _HEADER.size + count * _LEGACY.size else _RECORD
        if not count or istat[2] != _HEADER.size + count * record.size:
            raise ValueError("Unknown index record format or truncated file")
        blocks = {}
        size = dstat[2]
        if not size:
            raise ValueError("empty density container")
        store = _Store(stream, dstat, data, pinned)
        pos = 0
        dim = None
        for _ in range(count):
            row = record.unpack(src.read(record.size))
            if record is _LEGACY:
                row = (*row[:2], -1, *row[2:])
                if row[7] not in (0, 1):
                    raise ValueError("Unsupported legacy density family")
            (
                raw_name,
                offset,
                marker,
                n,
                cols,
                width,
                flag,
                family,
                code,
                a,
                b,
                c,
                d,
                root,
                e,
                f,
                g,
                mult,
                h,
            ) = row
            name = _string(raw_name)
            if name in blocks:
                raise ValueError(f"Duplicate density name: {name}")
            if (marker, width, flag, c, d, f, g) != (-1, 8, 0, 1, 1, -1, -1):
                raise ValueError(f"Unrecognized matrix encoding: {name}")
            if n <= 0 or n != cols or dim not in (None, n):
                raise ValueError(f"Incompatible dimensions: {name}")
            dim = n
            if offset != pos or offset + 8 * n * n > size:
                raise ValueError(f"Out-of-range, reordered or overlapping data: {name}")
            pos += 8 * n * n
            match = _STATE.fullmatch(name)
            scf_mult = None
            suffix = name[len(stem) + 1 :] if name.startswith(stem + ".") else ""
            if match:
                mm, rr, ch = match.groups()
                if (family, code, a, b, mult, root, e, h) != (
                    2,
                    1 if ch == "p" else 2,
                    1,
                    2,
                    int(mm),
                    int(rr),
                    0,
                    0,
                ):
                    raise ValueError(f"Inconsistent channel, multiplicity or root: {name}")
            elif family == 4 and suffix in ("scfp", "scfr"):
                ch = name[-1]
                if (code, a, b, mult, root, e, h) != (1 if ch == "p" else 2, 1, 2, -1, -1, -1, -1):
                    raise ValueError(f"Invalid global density record: {name}")
                mult = root = None
            elif family == 1 and suffix in ("scfp", "scfr", "P0.tmp", "P1.tmp"):
                expected, ch = {"scfp": (1, "p"), "scfr": (2, "r"), "P0.tmp": (5, "P0"), "P1.tmp": (6, "P1")}[
                    suffix
                ]
                if (code, a, b, root, e, h) != (expected, 1, 3, -1, -1, 0) or mult < 1:
                    raise ValueError(f"Invalid SCF density record: {name}")
                scf_mult = mult
                mult = root = None
            elif suffix in ("ded21", "ded31", "ded32", "pmp2ur"):
                tag = (11, 1, 1, 2) if suffix == "pmp2ur" else (0, 0, 0, 0)
                if (family, code, a, b, mult, root, e, h) != (*tag, 1, -1, -1, 0):
                    raise ValueError(f"Invalid auxiliary record: {name}")
                ch = "aux"
                mult = root = None
            else:
                raise ValueError(f"Unsupported density name: {name}")
            blocks[name] = Block(data, name, offset, n, ch, mult, root, family, code, scf_mult, store)
        if pos != size:
            raise ValueError("Unexpected trailing data in .densities")
    families = {v.family for v in blocks.values()}
    if families == {2, 4}:
        states = {(v.mult, v.root) for v in blocks.values() if v.mult is not None}
        if (
            not states
            or len(blocks) != 2 * (1 + len(states))
            or sum(x.family == 4 for x in blocks.values()) != 2
        ):
            raise ValueError("Expected paired .p and .r records for every state and global pair")
    elif 1 in families and families <= {0, 1, 11}:
        records = [x for x in blocks.values() if x.family == 1]
        names = {x.channel for x in records}
        if (
            names not in ({"p", "P0"}, {"p", "r", "P0", "P1"})
            or len({x.scf_mult for x in records}) != 1
            or ("r" not in names and records[0].scf_mult != 1)
        ):
            raise ValueError("Inconsistent SCF records")
    else:
        raise ValueError("Unsupported mixture of density families")
    return blocks


def read_index(path: str | Path, *, pinned=False) -> dict[str, Block]:
    """Strict indexed CAS API retained for the spin and state readers."""
    blocks = read_container(path, pinned=pinned)
    if {b.family for b in blocks.values()} != {2, 4}:
        raise ValueError("State access requires indexed CAS state densities")
    return blocks


def checked_matrix(block):
    """Read a Block and reject nonfinite entries or asymmetry above 1e-8.

    Return a read-only AO matrix. Symmetry alone does not verify particle
    counts or the physical meaning of the record.
    """
    from .orca_kernels import symmetry_scan

    d = block.matrix()
    result = symmetry_scan(d)
    if result is not None:
        if not result:
            raise ValueError(f"Non-finite or nonsymmetric matrix: {block.name}")
        return d
    # Check only one block triangle. Include every diagonal. Non-finite
    # entries yield +/-Inf or NaN on subtraction and fail the bound.
    n = d.shape[0]
    with np.errstate(invalid="ignore", over="ignore"):
        for i in range(0, n, 128):
            hi = min(n, i + 128)
            delta = d[i:hi, :hi] - d[:hi, i:hi].T
            np.abs(delta, out=delta)
            if not delta.max() <= 1.0e-8:
                raise ValueError(f"Non-finite or nonsymmetric matrix: {block.name}")
    return d


def metric_from_coefficients(coeff: np.ndarray) -> np.ndarray:
    """Infer S from full-rank real C[AO, MO] satisfying C.T @ S @ C = I.

    Use an independently sourced overlap when available. This fallback assumes
    a complete square orbital matrix, with no eliminated linear dependencies.
    """
    c = np.asarray(coeff)
    if (
        c.ndim != 2
        or not c.size
        or c.shape[0] != c.shape[1]
        or not np.isrealobj(c)
        or not np.all(np.isfinite(c))
    ):
        raise ValueError("Need the complete, real, finite AO × MO matrix")
    inv = np.linalg.inv(c.astype(np.float64, copy=False))
    s = inv.T @ inv
    if not np.allclose(s.diagonal(), 1.0, rtol=0.0, atol=1e-7):
        raise ValueError("Unexpected overlap diagonal. Verify AO normalization and MO orientation")
    return s
