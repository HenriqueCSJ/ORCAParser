"""ORCA companions. Read text Hessians, gradients, selected properties and binary OPT history."""

from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import struct
import numpy as np
from .orca_io import stable_open, atomic_output

_LIMIT = 64 * 1024**2


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def supports(path):
    """Suffix dispatch only. A positive answer does not validate the profile."""
    return Path(path).name.lower().endswith((".hess", ".engrad", ".property.txt", "_property.txt", ".opt"))


@dataclass
class Companion:
    """A JSON-compatible metadata dictionary and named read-only NumPy arrays.

    The metadata identify the profile, absolute source path and array shapes.
    Field suffixes identify units, including bohr, hartree (Eh), Eh per bohr
    and inverse centimetres (cm1). The payload is independent of the source
    file after decoding.
    """
    metadata: dict
    arrays: dict

    def save(self, dest):
        """Write the arrays and ``metadata_json`` to a new compressed NPZ file.

        The destination is published atomically. Existing files raise
        FileExistsError. Read with ``numpy.load(..., allow_pickle=False)``.
        """
        with atomic_output(dest) as out:
            from .orca_npz import savez_compressed

            savez_compressed(out, metadata_json=json.dumps(self.metadata, allow_nan=False), **self.arrays)


def _matrix(lines, n, m, dtype=float):
    """Consecutive column slabs with explicit zero-based row and column indices."""
    _check(0 < n and 0 < m and n * m <= 4_000_000 and n < len(lines), "invalid matrix dimensions")
    a = np.empty((n, m), dtype=dtype)
    i = j = 0
    while j < m:
        _check(i + n < len(lines), "truncated matrix")
        cols = lines[i].split()
        k = j + len(cols)
        _check(j < k <= m and cols == list(map(str, range(j, k))), "invalid column sequence")
        for r in range(n):
            cells = lines[i + 1 + r].split()
            _check(len(cells) == 1 + k - j and cells[0] == str(r), "invalid matrix row")
            a[r, j:k] = cells[1:]
        j = k
        i += n + 1
    _check(i == len(lines), "extra matrix records")
    return a


def _hess(t):
    s = {}
    for line in t.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("$"):
            key = line[1:]
            _check(key not in s, "duplicate Hessian section")
            rows = s[key] = []
        else:
            _check(bool(s), "missing Hessian header")
            rows.append(line)
    _check(
        s and next(iter(s)) == "orca_hessian_file" and list(s)[-1] == "end" and not s["end"],
        "expected ORCA Hessian header and terminator",
    )
    atoms = s["atoms"]
    n = int(atoms[0])
    _check(0 < n <= 666 and len(atoms) == n + 1, "invalid atom count")
    atoms = [r.split() for r in atoms[1:]]
    _check(all(len(x) == 5 for x in atoms), "invalid atom fields")
    a = dict(
        labels=np.array([x[0] for x in atoms]),
        masses=np.array([x[1] for x in atoms], float),
        xyz_bohr=np.array([x[2:] for x in atoms], float),
    )
    _check((a["masses"] > 0).all(), "invalid masses")
    dim = n * 3
    for key in ("hessian", "normal_modes"):
        if key not in s and key == "normal_modes":
            continue
        lines = s[key]
        _check(
            lines[0].split() == [str(dim)] * (2 if key == "normal_modes" else 1),
            "invalid " + key + " dimensions",
        )
        a[key] = _matrix(lines[1:], dim, dim)
    _check(np.allclose(a["hessian"], a["hessian"].T, rtol=0, atol=1e-8), "asymmetric Hessian")
    for key, cols in [("vibrational_frequencies", 2), ("ir_spectrum", 6), ("dipole_derivatives", 3)]:
        if key not in s:
            continue
        lines = s[key]
        _check(int(lines[0]) == dim and len(lines) == dim + 1, "invalid " + key + " size")
        values = np.array([r.split() for r in lines[1:]], float)
        _check(values.shape == (dim, cols), "invalid " + key + " shape")
        if key == "vibrational_frequencies":
            _check(np.array_equal(values[:, 0], np.arange(dim)), "invalid frequency indices")
            a["frequencies_cm1"] = values[:, 1]
        else:
            a[key] = values
    meta = dict(profile="orca-hess-text", atoms=n, dimensions=dim, sections=list(s))
    for name in ("frequency_scale_factor", "actual_temperature"):
        if name in s:
            meta[name] = float(" ".join(s[name]))
    if "frequencies_cm1" in a:
        meta["minimum_cm1"] = float(a["frequencies_cm1"].min())
    return meta, a


def _engrad(t):
    headings = [l.strip("# ") for l in t.splitlines() if l.startswith("#") and l.strip("# ")]
    _check(
        headings
        == [
            "Number of atoms",
            "The current total energy in Eh",
            "The current gradient in Eh/bohr",
            "The atomic numbers and current coordinates in Bohr",
        ],
        "unknown gradient file profile",
    )
    lines = [l.strip() for l in t.splitlines() if l.strip() and not l.startswith("#")]
    n = int(lines[0])
    _check(0 < n and len(lines) == 4 * n + 2, "invalid gradient count")
    xyz = np.array([x.split() for x in lines[2 + 3 * n :]], float)
    _check(xyz.shape == (n, 4) and np.isin(xyz[:, 0], np.arange(1, 119)).all(), "invalid atom data")
    return dict(profile="orca-engrad-text", atoms=n, energy_Eh=float(lines[1])), dict(
        Z=xyz[:, 0].astype("i4"),
        xyz_bohr=xyz[:, 1:],
        gradient_Eh_bohr=np.array(lines[2 : 2 + 3 * n], float).reshape(n, 3),
    )


def _opt(b):
    """Selected binary OPT layout only. No interpretation of internal-coordinate vectors."""
    _check(len(b) >= 68 and b[:1] != b"$", "expected the binary OPT history profile")
    header = struct.unpack_from("<3d7i2q", b)
    steps, d = header[-2:]
    _check(
        header[3:10] == (1, 0, 0, 1, 0, 0, 0)
        and np.isfinite(header[:3]).all()
        and 1 <= steps <= 5
        and d > 0
        and d % 3 == 0,
        "unknown OPT header",
    )
    off = 68 + 8 * steps * d
    _check(off + 44 <= len(b), "truncated OPT coordinates")
    info = struct.unpack_from("<11i", b, off)
    x, y, z = info[-3:]
    _check(
        info[:8] == (0, 0, 0, 0, -1, -1, 0, 0) and min(x, y, z) >= 0 and x + y + z > 0, "unknown OPT topology"
    )
    pos = off + 44 + 4 * (3 * x + 5 * y + 5 * z)
    k = x + y + z
    _check(
        pos + 16 + 8 * steps + 64 + 8 * steps * (d + 2 * k) == len(b), "unrecognized OPT record boundaries"
    )
    _check(struct.unpack_from("<qq", b, pos) == (0, steps), "invalid OPT energy count")
    energies = np.frombuffer(b, "<f8", steps, pos + 16)
    pos += 16 + steps * 8
    for i, axis in enumerate((d, k, k)):
        _check(struct.unpack_from("<qq", b, pos) == (steps, axis), "invalid OPT matrix dimensions")
        pos += 16
        if i == 0:
            grad = np.frombuffer(b, "<f8", steps * d, pos).reshape(steps, -1, 3)
        pos += 8 * steps * axis
    _check(b[pos:] == bytes(16), "unexpected OPT trailer")
    return dict(
        profile="orca-opt-binary-history",
        atoms=d // 3,
        steps=steps,
        last_history_energy_Eh=float(energies[-1]),
        internal_vectors_decoded=False,
    ), dict(
        xyz_bohr=np.frombuffer(b, "<f8", steps * d, 68).reshape(steps, -1, 3),
        energy_Eh=energies,
        gradient_Eh_bohr=grad,
    )


_SECTION = re.compile(r"^\$([^\n]+)$", re.M)
_TYPED = re.compile(r'^[ \t]+&(\w+)\s+\[&Type "(\w+)"([^\n\]]*)\][ \t]*(.*)$', re.M)
_SELECT = {
    "Geometry",
    "Single_Point_Data",
    "Calculation_Status",
    "SCF_Nuc_Gradient",
    "CAS_SCF_Energies",
    "CAS_PT2_Energies",
    "MDCI_Energies",
    "MDCI_LED",
    "Hessian",
}


def _fields(text):
    items = list(_TYPED.finditer(text))
    fields = {}
    for i, m in enumerate(items):
        name, kind, descriptor, raw = m.groups()
        key = name.lower()
        _check(key not in fields, "duplicate field " + name)
        if kind in ("ArrayOfDoubles", "ArrayOfIntegers", "Coordinates"):
            dim = re.search(r"&Dim\s*\((\d+),\s*(\d+)\)", descriptor)
            _check(dim, "missing dimensions")
            rows, cols = map(int, dim.groups())
            end = items[i + 1].start() if i + 1 < len(items) else len(text)
            lines = [l for l in text[m.end() : end].splitlines() if l.strip()]
            if kind == "Coordinates":
                _check(
                    '&Units "Bohr"' in descriptor and len(lines) == rows > 0 and cols == 4,
                    "unsupported geometry dimensions or units",
                )
                xyz = [l.split() for l in lines]
                _check(all(len(x) == 4 for x in xyz), "invalid geometry record")
                fields["labels"] = np.array([x[0] for x in xyz])
                value = np.array([x[1:] for x in xyz], float)
            else:
                value = _matrix(lines, rows, cols, float if kind == "ArrayOfDoubles" else np.int64)
        elif kind in ("Integer", "Double"):
            value = (int if kind == "Integer" else float)(raw.split()[0])
            _check(math.isfinite(value), "non-finite property")
        elif kind == "String":
            value = json.JSONDecoder().raw_decode(raw)[0]
            _check(isinstance(value, str), "bad string value")
        elif kind == "Boolean":
            token = raw.split()[0].lower()
            _check(token in ("true", "false"), "unknown Boolean")
            value = token == "true"
        else:
            continue
        fields[key] = value
    return fields


def _properties(t):
    version = re.search(r"\*+ ORCA (6\.\d+\.\d+) \*+", t[:190])
    _check(version, "expected ORCA 6 property text")
    tags = list(_SECTION.finditer(t))
    _check(
        tags and len(tags) % 2 == 0 and not t[tags[-1].end() :].strip(), "invalid property section boundaries"
    )
    counts = Counter()
    a = {}
    meta = dict(profile="orca-property-text", version=version[1])
    selected = {}
    for start, end in zip(tags[::2], tags[1::2]):
        name = start[1].strip()
        _check(name != "End" and end[1].strip() == "End", "missing $End in " + name)
        counts[name] += 1
        if name not in _SELECT:
            continue
        part = t[start.end() : end.start()]
        idx = re.search(r"(?m)^[ \t]+&GeometryIndex\s+(\d+)\s*$", part)
        _check(idx, "missing geometry index for " + name)
        selected.setdefault(name, []).append((int(idx[1]), _fields(part)))
    _check("Geometry" in selected, "missing geometry")
    meta["sections"] = dict(counts)
    meta["decoded_sections"] = list(selected)
    for name, group in selected.items():
        a[name + "_index"] = np.array([index for index, _ in group])
        if name == "Geometry":
            coords = [row["cartesiancoordinates"] for _, row in group]
            _check(
                all(len(x) == row["natoms"] for x, (_, row) in zip(coords, group)), "geometry count mismatch"
            )
            a["xyz_bohr"] = np.stack(coords)
            a["labels"] = np.stack([row["labels"] for _, row in group])
            meta.update(atoms=len(coords[-1]), geometries=len(coords))
        elif name == "SCF_Nuc_Gradient":
            grads = [row["grad"] for _, row in group]
            _check(
                all(g.shape == (row["natoms"] * 3, 1) for g, (_, row) in zip(grads, group)),
                "gradient dimensions",
            )
            a["gradient_Eh_bohr"] = np.stack(grads).reshape(len(group), -1, 3)
        elif name == "Single_Point_Data":
            a["energy_Eh"] = np.array([row["finalenergy"] for _, row in group])
            meta["last_energy_Eh"] = float(a["energy_Eh"][-1])
        elif name == "Calculation_Status":
            meta["status"] = group[-1][1]["status"]
        else:
            for j, (_, row) in enumerate(group):
                prefix = name + ("" if len(group) == 1 else "_" + str(j))
                if name == "MDCI_LED":
                    nf = row["numoffragments"]
                    _check(
                        all(
                            row[x].shape == (nf, nf)
                            for x in ("electrostref", "exchangeref", "dispcontr", "dispweak")
                        ),
                        "invalid LED matrix dimensions",
                    )
                    meta["fragments"] = nf
                if name.startswith("CAS_"):
                    nr = row["ntotalroots"]
                    _check(
                        all(row[x].shape == (nr, 1) for x in ("totalenergy", "mult", "root", "block")),
                        "inconsistent CAS state count",
                    )
                    meta[prefix + "_states"] = nr
                if name == "Hessian":
                    matrix = row["hessian"]
                    _check(matrix.shape == (3 * meta["atoms"],) * 2, "invalid property Hessian")
                for key, value in row.items():
                    a[prefix + "_" + key] = np.asarray(value)
    return meta, a


def _legacy(t):
    _check("!PROPERTIES!" in t[:200] and "!GEOMETRIES!" in t, "missing legacy property markers")
    header = re.compile(r"Number of atoms:\s+(\d+)\s+Geometry Index:\s+(\d+)\s+Coordinates:\s*\n")
    geoms = list(header.finditer(t))
    _check(geoms, "expected legacy geometry")
    xyz = []
    labels = []
    for m in geoms:
        n = int(m[1])
        rows = [r.split() for r in t[m.end() :].splitlines()[:n]]
        _check(
            len(rows) == n > 0 and all(len(r) == 5 and r[0] == str(i) for i, r in enumerate(rows)),
            "bad legacy atom rows",
        )
        xyz.append([x[2:] for x in rows])
        labels.append([x[1] for x in rows])
    a = dict(
        xyz_raw=np.array(xyz, float),
        labels=np.array(labels),
        Geometry_index=np.array([int(m[2]) for m in geoms]),
    )
    meta = dict(
        profile="orca-property-legacy-text",
        atoms=n,
        geometries=len(geoms),
        sections=dict(Counter(x.strip() for x in _SECTION.findall(t))),
    )
    energies = re.findall(r"(?m)^[ \t]+SCF Energy:\s+(\S+)", t)
    if energies:
        a["scf_energy"] = np.array(energies, float)
    if "MDCI_LED" in meta["sections"]:
        hit = re.search(r"Number of Fragments\s+(\d+)", t)
        _check(hit, "missing fragment count")
        nf = int(hit[1])
        _check(0 < nf <= 10, "unsupported legacy fragment count")
        meta["fragments"] = nf
        for name, key in [
            ("Electrostatics (REF)", "electrostref"),
            ("Exchange (REF)", "exchangeref"),
            ("Dispersion (strong pairs)", "dispcontr"),
            ("Dispersion (weak pairs)", "dispweak"),
        ]:
            parts = t.split("The Matrix of " + name + ":")
            _check(len(parts) == 2, "absent or repeated legacy LED matrix")
            a["MDCI_LED_" + key] = _matrix(parts[1].lstrip().splitlines()[: nf + 1], nf, nf)
    return meta, a


def read(path):
    """Decode a supported ORCA companion file and return a Companion.

    Accepts binary .opt history, text .hess and .engrad files, and supported
    .property.txt or _property.txt sections including the legacy profile.
    A single file must be nonempty and at most 64 MiB. Arrays use the original
    ordering. Coordinates are in bohr, energies in hartree and gradients in
    hartree per bohr. Use ``result.metadata`` for the JSON-compatible summary
    and ``result.arrays`` for numerical values.

    Unsupported formats, inconsistent shapes and nonfinite fields raise
    ValueError. I/O errors and detected input changes propagate as OSError.
    """
    p = Path(path)
    _check(supports(p), "unsupported companion filename")
    with stable_open(p) as (f, stamp, _):
        _check(0 < stamp[2] <= _LIMIT, "companion must be nonempty and at most 64 MiB")
        b = f.read(stamp[2])
        _check(len(b) == stamp[2], "short companion read")
    ext = p.suffix.lower()
    try:
        if ext == ".opt":
            meta, a = _opt(b)
        else:
            _check(b"\0" not in b, "binary input passed to text reader")
            t = b.decode("utf-8-sig").replace("\r\n", "\n")
            parser = {".hess": _hess, ".engrad": _engrad}.get(
                ext, _legacy if "!PROPERTIES!" in t[:200] else _properties
            )
            meta, a = parser(t)
        for name, array in a.items():
            if array.dtype.kind in "fi":
                _check(np.isfinite(array).all(), "non-finite field " + name)
            array.setflags(write=False)
        meta.update(source=str(p.absolute()), arrays={k: list(v.shape) for k, v in a.items()})
        json.dumps(meta, allow_nan=False)
        return Companion(meta, a)
    except (KeyError, IndexError, ValueError, OverflowError, TypeError, AttributeError, struct.error) as exc:
        raise ValueError(f"{p}: invalid or unsupported companion ({exc})") from exc


def summary(path):
    """Read and validate a companion, returning metadata and shapes without the arrays."""
    return read(path).metadata


def main():
    """Print companion metadata as JSON and optionally preserve the named arrays in NPZ."""
    parser = argparse.ArgumentParser(
        prog="python -m orca_parser.binary.companion_reader",
        description="Read a completed ORCA companion file up to 64 MiB.\nPrint metadata and array shapes as JSON.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example\n  %(prog)s run.hess --out hessian.npz",
    )
    parser.add_argument(
        "path",
        type=Path,
        help="Binary .opt history, text .hess or .engrad, or supported .property.txt and _property.txt output.",
    )
    parser.add_argument(
        "--out", type=Path, help="Write named arrays and metadata_json to a new compressed .npz file."
    )
    args = parser.parse_args()
    try:
        record = read(args.path)
        if args.out:
            record.save(args.out)
        print(json.dumps(record.metadata, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
