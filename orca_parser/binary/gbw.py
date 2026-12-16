"""Read-only ORCA orbital containers. C[channel, AO, orbital], zero-based."""

from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache
import math
import struct
import numpy as np

from .orca_io import stable_open, ChangedInput, atomic_output
import os

from .orca_core import __version__ as __version__, KINDS, require

_SHELL = np.dtype([("header", "<i4", 4), ("alpha", "<f8", 37), ("coef", "<f8", 37)])
_SLOTS = np.arange(37)

# Observed in the ORCA 5.0.3 ptr40 family. The meaning of this word is
# unknown. Only the exact def2-QZVP hydrogen record seen alongside matching
# FILE.47 basis and AO overlap data is admitted, regardless of filename.
_H_WORD = int.from_bytes(b"em. ", "little")
_H_ALPHA = (
    190.69169,
    28.605532,
    6.5095943,
    1.8412455,
    0.59853725,
    0.21397624,
    0.080316286,
    2.292,
    0.838,
    0.292,
    2.062,
    0.662,
    1.397,
)
_H_COEF = (
    0.19539551943609335,
    0.3636605440146187,
    0.612836556303589,
    0.9148894972451831,
    0.4849851938234363,
    0.2242251153390548,
    0.10752583044399641,
    4.019836178398805,
    1.1428654695654925,
    0.305962817974644,
    10.115217842262354,
    1.3850694971441344,
    12.097398667479029,
)


def _legacy_hydrogen(records, counts, Z, charge):
    """Check all H contractions, the word location, and all other words."""
    h = np.flatnonzero(Z == 1)
    counts = np.asarray(counts)
    if not len(h) or np.any(counts[h] != 10) or np.any(charge[h] != 1):
        return False
    first = (np.cumsum(counts) - counts)[h]
    flags = records["header"][:, 3]
    if np.count_nonzero(flags) != len(h) or np.any(flags[first + 1] != _H_WORD):
        return False
    rows = records[first[:, None] + np.arange(10)]
    if np.any(rows["header"][:, :, 0] != (0, 0, 0, 0, 1, 1, 1, 2, 2, 3)) or np.any(
        rows["header"][:, :, 2] != (4, 1, 1, 1, 1, 1, 1, 1, 1, 1)
    ):
        return False
    used = _SLOTS < rows["header"][:, :, 2, None]
    return np.all(rows["alpha"][used].reshape(len(h), -1) == _H_ALPHA) and np.all(
        rows["coef"][used].reshape(len(h), -1) == _H_COEF
    )


# A suffix is a hint about semantics. It never determines either the binary
# layout or whether the contents pass structural validation.
VECTOR_NAMES = {
    "gbw": ("occupations", "energies_Eh"),
    "qro": ("occupations", "energies_Eh"),
    "uno": ("occupations", "raw_vector2"),
    "unso": ("spin_weights", "raw_vector2"),
    "nto": ("nto_weights", "raw_vector2"),
}


def orbital_kind(path, override=None):
    """Return the validated kind override or infer a family from the filename.

    Compound names such as ``job.loc.gbw`` retain their derivative kind.
    A name is a hint for vector semantics. The reader checks file layout
    separately and falls back to raw vectors for generic names.
    """
    if override not in (None, "auto"):
        require(override in KINDS, "unknown orbital kind")
        return override
    p = Path(path)
    suffix = p.suffix.lower().lstrip(".")
    if suffix == "gbw":
        # ORCA also uses compound names, for instance job.loc.gbw.
        variant = p.with_suffix("").suffix.lower().lstrip(".")
        if variant in KINDS:
            return variant
    return suffix if suffix in KINDS else "generic"


@dataclass(frozen=True)
class Shell:
    """One contracted shell in original AO order.

    ``atom`` and ``first`` are zero-based atom and starting AO indices.
    ``l`` is angular momentum. ``exp`` contains exponents in inverse square
    bohr and ``coef`` holds the stored contraction coefficients.
    """
    atom: int
    l: int
    first: int
    exp: np.ndarray
    coef: np.ndarray

    @property
    def scale(self):
        """Normalize a contraction for real Racah harmonics."""
        a, c, l = self.exp, self.coef, self.l
        norm2 = (np.outer(c, c) / (a[:, None] + a) ** (l + 1.5)).sum()
        norm2 *= 2 * math.pi * math.gamma(l + 1.5) / (2 * l + 1)
        require(norm2 > 0 and math.isfinite(norm2), "invalid contraction")
        return 1 / math.sqrt(norm2)


@dataclass(frozen=True)
class _Basis:
    """Only immutable values are shared. Arrays and shell tuples are per GBW."""

    headers: tuple
    exponents: bytes
    coefficients: bytes
    variant: str
    words: tuple

    def arrays(self):
        """Return read-only float64 views of the stored exponents and coefficients."""
        return (np.frombuffer(self.exponents, "<f8"), np.frombuffer(self.coefficients, "<f8"))

    def materialize(self, writable=False):
        """Build the ordered shell tuple, copying primitive arrays for writable access."""
        a, c = self.arrays()
        if writable:
            a, c = a.copy(), c.copy()
        return tuple(Shell(atom, l, start, a[lo:hi], c[lo:hi]) for atom, l, start, lo, hi in self.headers)


class _ShellField:
    """Keep the public dataclass field and tuple API lazy for read-only reads."""

    def __set__(self, obj, value):
        obj.__dict__["_basis" if isinstance(value, _Basis) else "shells"] = value

    def __get__(self, obj, cls=None):
        if obj is None:
            # Dataclasses treat this as a field without a default.
            raise AttributeError("shells")
        state = obj.__dict__
        result = state.get("shells")
        if result is not None:
            return result
        # Concurrent first accesses may construct equivalent tuples. Publish
        # only one complete immutable result and never share it across files.
        return state.setdefault("shells", state["_basis"].materialize())


def _unpack_basis(raw, counts, n, legacy):
    """Validate all used primitive slots. Ignore only unused slot padding."""
    records = np.frombuffer(raw, dtype=_SHELL)
    angular, starts, lengths, flags = records["header"].T
    variant = "standard"
    nonzero = flags.any()
    if (
        nonzero
        and legacy is not None
        and _legacy_hydrogen(records, counts, np.frombuffer(legacy[0], int), np.frombuffer(legacy[1], float))
    ):
        variant = "ptr40-H-QZVP-em"
    if not (
        (angular >= 0).all()
        and (angular <= 4).all()
        and (lengths > 0).all()
        and (lengths <= 37).all()
        and (not nonzero or variant != "standard")
    ):
        bad = int(
            np.flatnonzero(
                (angular < 0)
                | (angular > 4)
                | (lengths < 1)
                | (lengths > 37)
                | ((flags != 0) & (variant == "standard"))
            )[0]
        )
        stop = np.cumsum(counts)
        atom = int(np.searchsorted(stop, bad, side="right"))
        local = bad - int(stop[atom] - counts[atom])
        raise ValueError(
            f"unsupported or inconsistent shell at atom {atom}, "
            f"shell {local}, AO {starts[bad]} (l={angular[bad]}, "
            f"primitives={lengths[bad]}, flag={flags[bad]})"
        )
    ends = np.cumsum(2 * angular + 1, dtype=np.int64)
    require(
        starts[0] == 0 and np.array_equal(starts[1:], ends[:-1]) and ends[-1] == n,
        "basis / orbital count mismatch",
    )
    valid_slots = _SLOTS < lengths[:, None]
    alpha = records["alpha"][valid_slots]
    coef = records["coef"][valid_slots]
    offsets = lengths.cumsum().tolist()
    beg = [0] + offsets[:-1]
    require(
        np.isfinite(alpha).all()
        and (alpha > 0).all()
        and np.isfinite(coef).all()
        and np.logical_or.reduceat(coef != 0, beg).all(),
        "invalid primitive",
    )
    atoms = np.repeat(np.arange(len(counts)), counts).tolist()
    headers = tuple(zip(atoms, angular.tolist(), starts.tolist(), beg, offsets))
    return _Basis(headers, alpha.tobytes(), coef.tobytes(), variant, tuple(flags.tolist()) if nonzero else ())


# Each entry is limited to 512 shells. Cache equality uses the complete primary
# records plus atom partition, AO dimension and any legacy validation context.
_reuse_basis = lru_cache(maxsize=16)(_unpack_basis)


def _basis_export(basis):
    headers = np.array([(a, l, s, j - i) for a, l, s, i, j in basis.headers])
    scales = np.array([shell.scale for shell in basis.materialize()])
    return headers.tobytes(), scales.tobytes()


_reuse_export = lru_cache(maxsize=16)(_basis_export)


@dataclass(frozen=True)
class GBW:
    """Decoded GBW-family geometry, basis, orbital sets and metadata.

    ``xyz`` contains Cartesian positions in bohr. ``Z`` and ``charge`` hold
    atomic numbers and nuclear charges. ``C[channel, AO, MO]`` stores real
    float64 coefficients with zero-based indices. Read ``vector_names``
    before interpreting the legacy ``occ`` and ``energy`` attributes. Only
    ``energies_Eh`` identifies orbital energies in hartree. Derivatives can
    store weights or unassigned vectors in the same slots.

    A mapped coefficient view keeps its backing input alive. Copy the
    needed columns and release the GBW and any other views before changing
    or removing the original file.
    """
    source: Path
    profile: str
    Z: np.ndarray
    charge: np.ndarray
    xyz: np.ndarray
    shells: tuple = _ShellField()
    C: np.ndarray
    occ: np.ndarray  # raw vector 1, legacy API
    energy: np.ndarray  # raw vector 2, legacy API
    meta: np.ndarray
    kind: str = "gbw"
    layout: str = ""
    fragments: np.ndarray | None = None
    checked: bool = True
    trailing_bytes: int = 0
    basis_variant: str = "standard"
    opaque_shell_words: tuple = ()

    @property
    def n(self):
        """Return the AO dimension and stored number of orbital columns per channel."""
        return self.C.shape[1]

    @property
    def vector_names(self):
        """Return the semantic names of the two vectors, using raw names when unknown."""
        return VECTOR_NAMES.get(self.kind, ("raw_vector1", "raw_vector2"))

    @property
    def ghosts(self):
        """Return the atom mask identifying zero nuclear charges."""
        return self.charge == 0

    @property
    def raw_vector1(self):
        """Return the first stored vector for each channel, also exposed as ``occ``."""
        return self.occ

    @property
    def raw_vector2(self):
        """Return the second stored vector for each channel, also exposed as ``energy``."""
        return self.energy

    def require_state_source(self):
        """Raise ValueError unless this is a common-orbital parent GBW without ghosts."""
        require(
            self.kind == "gbw"
            and self.source.suffix.lower() == ".gbw"
            and len(self.C) == 1
            and not self.ghosts.any(),
            "SA state densities require the original common-orbital .gbw and its own sidecars",
        )

    def columns(self, indices, channel=0, *, nonzero=False):
        """Copy finite coefficients as [AO, selected MO] in the requested order.

        Use distinct zero-based MO indices and a zero-based channel. Set
        ``nonzero=True`` to reject unpopulated columns, for example in an NTO set.
        """
        ix = np.asarray(indices)
        require(
            ix.ndim == 1
            and ix.size
            and ix.dtype.kind in "iu"
            and ix.min() >= 0
            and ix.max() < self.n
            and len(set(ix.tolist())) == ix.size,
            "invalid or repeated orbital indices",
        )
        require(isinstance(channel, (int, np.integer)) and 0 <= channel < len(self.C), "invalid channel")
        arr = self.C[channel][:, ix]
        require(np.isfinite(arr).all(), "non-finite orbital coefficients")
        if nonzero:
            empty = ix[~np.any(arr, axis=0)]
            require(not len(empty), f"empty orbital column(s) {empty.tolist()}")
        return arr

    def overlap(self, spin=0):
        """Infer the AO metric S satisfying C.T @ S @ C = I for one channel.

        Requires a complete, full-rank orthonormal set. Incomplete, singular
        or NTO sources raise ValueError. Use the original GBW metric instead.
        """
        require(self.kind != "nto", "NTO sets can be incomplete; use the parent GBW metric")
        require(0 <= spin < len(self.C), "invalid spin channel")
        c = self.C[spin]
        require(
            np.isfinite(c).all() and np.all(np.any(c, axis=0)),
            "cannot infer overlap from incomplete orbitals",
        )
        try:
            inv = np.linalg.inv(c)
        except np.linalg.LinAlgError as exc:
            raise ValueError("singular orbital matrix; supply the parent GBW metric") from exc
        S = inv.T @ inv
        require(
            np.isfinite(S).all() and np.max(abs(S.diagonal() - 1)) < 1e-6,
            "cannot infer metric from this MO set",
        )
        return S

    def save(
        self, file, indices=None, channel=None, *, nto_pair=None, occupation_check=None, compressed=True
    ):
        """Write coefficients, basis and metadata to a new NPZ file or binary stream.

        By default all channels and MO columns are included. Use zero-based
        ``indices`` and ``channel`` to select a subset. The archive retains the
        original indices and semantic vector names. Optional ``nto_pair`` and
        ``occupation_check`` records must match the selection. Filesystem paths
        are published atomically and an existing destination raises FileExistsError.
        """
        if isinstance(file, (str, os.PathLike)):
            dest = Path(file)
            if not str(dest).endswith(".npz"):
                dest = dest.with_name(dest.name + ".npz")
            with atomic_output(dest) as stream:
                return self.save(
                    stream,
                    indices,
                    channel,
                    nto_pair=nto_pair,
                    occupation_check=occupation_check,
                    compressed=compressed,
                )
        ids = np.arange(self.n) if indices is None else np.asarray(indices)
        ch = np.arange(len(self.C)) if channel is None else np.asarray([channel])
        require(ch.dtype.kind in "iu" and ch.min() >= 0 and ch.max() < len(self.C), "bad channel")
        if indices is not None:
            coeff = np.stack([self.columns(ids, j) for j in ch])
        else:
            coeff = self.C if channel is None else self.C[channel : channel + 1]
        if not self.checked:
            check_finite(coeff)
        k1, k2 = self.vector_names
        value = {k1: self.occ[ch][:, ids], k2: self.energy[ch][:, ids]}
        if nto_pair is not None:
            require(
                self.kind == "nto"
                and ids.tolist() == [nto_pair["hole"], nto_pair["particle"]]
                and ch.tolist() == [nto_pair["channel"]],
                "inconsistent NTO selection",
            )
            value.update(
                pair_number=nto_pair["pair"], hole_index=nto_pair["hole"], particle_index=nto_pair["particle"]
            )
            if "printed" in nto_pair:
                value["printed_nto_weight"] = nto_pair["printed"]
        if occupation_check is not None:
            q = occupation_check
            require(
                self.kind == "natorbs"
                and q["source"] == self.source.name
                and q["raw_vector1"] == self.occ[0, q["first"] : q["last"] + 1].tolist(),
                "occupation check belongs to a different file",
            )
            value.update(
                printed_active_indices=np.arange(q["first"], q["last"] + 1),
                printed_Nocc=np.array(q["printed_Nocc"]),
                printed_source=q["output"],
                printed_mult=q["mult"],
                printed_root=q["root"],
                occupations_match=q["ok"],
                mismatched_indices=np.array(q["mismatched_indices"], dtype=int),
            )
        if self.fragments is not None:
            value["fragment_ids"] = self.fragments
        if self.opaque_shell_words:
            value["basis_variant"] = self.basis_variant
            value["opaque_shell_words"] = np.asarray(self.opaque_shell_words, dtype="<i4")
        basis = self.__dict__.get("_basis")
        if basis is not None:
            export = _reuse_export if len(basis.headers) <= 512 else _basis_export
            info, scales = export(basis)
            shell_info = np.frombuffer(info, int).reshape(-1, 4)
            exponents, stored = basis.arrays()
            scale = np.frombuffer(scales, float)
        else:
            shell_info = np.array([(s.atom, s.l, s.first, len(s.exp)) for s in self.shells])
            exponents = np.concatenate([s.exp for s in self.shells])
            stored = np.concatenate([s.coef for s in self.shells])
            scale = np.array([s.scale for s in self.shells])
        from .orca_npz import savez_compressed

        (savez_compressed if compressed else np.savez)(
            file,
            source=self.source.name,
            kind=self.kind,
            profile=self.profile,
            layout=self.layout,
            opaque_trailing_bytes=self.trailing_bytes,
            xyz_bohr=self.xyz,
            atomic_numbers=self.Z,
            nuclear_charges=self.charge,
            ghost_mask=self.ghosts,
            C=coeff,
            mo_indices=ids,
            channels=ch,
            raw_metadata=self.meta[ch][:, :, ids],
            vector_names=np.array([k1, k2]),
            shells=shell_info,
            primitive_exponents=exponents,
            stored_coefficients=stored,
            harmonic_scale=scale,
            **value,
        )


def check_finite(coefficients):
    """Raise ValueError on nonfinite MO coefficients using native or chunked NumPy checks."""
    from .orca_kernels import finite_scan

    result = finite_scan(coefficients)
    if result is not None:
        require(result, "non-finite MO coefficients")
        return
    for mat in coefficients:
        step = max(1, 1_048_576 // mat.shape[1])
        for i in range(0, mat.shape[0], step):
            require(np.isfinite(mat[i : i + step]).all(), "non-finite MO coefficients")


def read(path, *, kind=None, mapped=False, check=True, allow_ghosts=False, buffered=False, readonly=False):
    """Decode a real ptr40 or ptr72 orbital container into a GBW record.

    Set ``kind`` for a renamed file. The default infers vector semantics
    from the filename. ``allow_ghosts=True`` admits zero nuclear charges.
    Unsupported charges, layouts and inconsistent blocks raise ValueError.
    ``check=False`` skips only the full coefficient scan for metadata access.

    By default coefficients are copied. ``mapped=True`` retains a read-only
    file mapping. ``buffered=True`` reads a private buffer through the orbital
    boundary. These options are mutually exclusive. ``readonly=True`` marks
    returned arrays read-only. For shared access prefer ``checked_read``.
    """
    path = Path(path)
    flavor = orbital_kind(path, kind)
    require(not (buffered and mapped), "choose buffered or mapped")
    with stable_open(path) as (f, stamp, _):
        size = stamp[2]
        require(size >= 72, "truncated GBW header")
        f.seek(0)
        h = struct.unpack("<9q", f.read(72))
        if h[0] == -1 and h[3] == 72:
            profile = "ptr72"
            g, a, m = h[4:7]
            minimum, stride, header = 72, 56, 12
        elif h[0] == 40:
            profile = "ptr40"
            g, a, m = h[1:4]
            minimum, stride, header = 40, 68, 8
        else:
            raise ValueError("unknown GBW header; expected ptr72 or ptr40")
        require(
            minimum <= min(g, a) and g != a and max(g, a) < m and m + header <= size,
            "invalid, duplicate or unsupported block offsets",
        )
        # Geometry and basis exchange positions across ORCA writer paths.
        # Neither can borrow space from the adjacent block.
        g_end = a if g < a else m
        a_end = g if a < g else m
        layout = "geometry-basis-MO" if g < a else "basis-geometry-MO"
        if buffered:
            f.seek(m)
            head = f.read(8)
            if len(head) != 8:
                raise ChangedInput("short MO header")
            sc, nc = struct.unpack("<ii", head)
            cutoff = m + header + sc * (8 * nc * nc + 24 * nc)
            require(sc in (1, 2) and nc > 0 and cutoff <= size, "unrecognized MO dimensions or truncated GBW")
            f.seek(0)
            raw = f.read(cutoff)
            if len(raw) != cutoff or raw[:72] != struct.pack("<9q", *h) or raw[m : m + 8] != head:
                raise ChangedInput("changed header or short orbital read")
        else:
            raw = np.memmap(f, dtype="u1", mode="r", shape=(size,))

        def get(pos, fmt, limit):
            require(0 <= pos <= limit - struct.calcsize("<" + fmt), "record crosses block boundary")
            return struct.unpack_from("<" + fmt, raw, pos)

        sets, n = get(m, "ii", size)
        per = 8 * n * n + 24 * n
        end = m + header + sets * per
        require(sets in (1, 2) and n > 0 and end <= size, "unrecognized MO dimensions or truncated GBW")
        # The TDDFT writer can append amplitudes. Only tolerate a declared
        # extension starting exactly at the computed MO boundary. Never
        # interpret it or report it as checked.
        ext = h[7:9] if profile == "ptr72" else h[4:5]
        ptrs = [x for x in ext if x]
        require(
            (not ptrs and end == size)
            or (profile == "ptr72" and h[7] == 0 and h[8] == end and size - end >= 60),
            "inconsistent extension pointers or unannounced trailing bytes",
        )
        if header == 12:
            require(get(m + 8, "i", size) == (0,), "nonzero MO flag not supported")
        (nat,) = get(g, "i", g_end)
        require(0 < nat < 100000 and g + 4 + stride * nat <= g_end, "inconsistent atom records")
        atom_start = g + 4
        numbers = np.ndarray((nat, 2), "<i4", raw, atom_start + 48, (stride, 4))
        coords = np.ndarray((nat, 4), "<f8", raw, atom_start, (stride, 8))
        Z = numbers[:, 0].astype(int)
        charge = coords[:, 3].copy()
        xyz = coords[:, :3].copy()
        frag = numbers[:, 1].astype(int) if profile == "ptr72" else None
        require(np.isfinite(xyz).all() and ((Z >= 1) & (Z <= 118)).all(), "invalid geometry")
        valid = np.abs(charge - Z) <= 1.0e-8
        if allow_ghosts:
            valid |= charge == 0
        require(
            valid.all(), "unexpected nuclear charges; zero-charge centers need allow_ghosts, ECP unsupported"
        )
        require(get(a + 4, "i", a_end) == (nat,), "basis / geometry mismatch")
        # Validate headers and primitives in vector operations instead of
        # dispatching several tiny NumPy reductions for each shell.
        j = a + 8
        view = memoryview(raw)
        chunks = []
        counts = []
        total = 0
        for atom in range(nat):
            idx, count = get(j, "ii", a_end)
            j += 8
            require(
                idx == atom and 0 < count <= n - total and j + 608 * count <= a_end,
                "invalid or overlapping atom basis block",
            )
            chunks.append(view[j : j + 608 * count])
            counts.append(count)
            total += count
            j += 608 * count
        legacy = None
        if profile == "ptr40" and g < a and get(a, "i", a_end) == (5,):
            legacy = (Z.tobytes(), charge.tobytes())
        decode = _reuse_basis if total <= 512 else _unpack_basis
        try:
            basis = decode(b"".join(chunks), tuple(counts), n, legacy)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        shells = basis if readonly else basis.materialize(writable=True)
        base = m + header
        C = np.ndarray((sets, n, n), dtype="<f8", buffer=raw, offset=base, strides=(per, n * 8, 8))
        off = base + 8 * n * n
        occ = np.ndarray((sets, n), "<f8", raw, off, (per, 8)).copy()
        energy = np.ndarray((sets, n), "<f8", raw, off + 8 * n, (per, 8)).copy()
        meta = np.ndarray((sets, 2, n), "<i4", raw, off + 16 * n, (per, 4 * n, 4)).copy()
        require(np.isfinite(energy).all() and np.isfinite(occ).all(), "non-finite orbital metadata")
        if flavor in ("gbw", "qro", "uno"):
            require(occ.min() >= -1e-6 and occ.max() <= 2 + 1e-6, "invalid orbital occupation")
        if check:
            check_finite(C)
        if not mapped and not (buffered and readonly):
            C = C.copy()
        if readonly:
            for arr in (C, Z, charge, xyz, frag, occ, energy, meta):
                if arr is not None:
                    arr.setflags(write=False)
    return GBW(
        path,
        profile,
        Z,
        charge,
        xyz,
        shells,
        C,
        occ,
        energy,
        meta,
        flavor,
        layout,
        frag,
        check,
        size - end,
        basis.variant,
        basis.words,
    )
