"""Read state-specific QD densities from the observed unindexed ORCA 6.1 layout.

This module requires a matching output and original GBW. It never fabricates a
.densitiesinfo file or assigns positions by size alone.
"""

from pathlib import Path
import mmap
import re
import os
from .orca_io import stable_open, pread_exact
import numpy as np
from .gbw import read, require
from .orbital_checks import parse_output

_MARK = b"State-specific QD-NEVPT2 population analysis"
_MULL = b"MULLIKEN ATOMIC CHARGES AND SPIN DENSITIES"
_POP = re.compile(rb"^\s*(\d+)\s+[A-Za-z]+\s*:\s*([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s*$")


def populations(path, count, natoms):
    """Independent state labels and two six-decimal Mulliken columns."""
    results = {}
    with stable_open(path) as (f, _, check), mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        begin = data.find(_MARK)
        require(
            begin >= 0 and data.find(_MARK, begin + len(_MARK)) < 0,
            "missing or duplicate QD population section",
        )
        cursor = begin
        for _ in range(count):
            i = data.find(_MULL, cursor)
            require(i >= 0, "missing QD Mulliken reference")
            j = data.rfind(b"BLOCK ", begin, i)
            k = data.rfind(b"Root ", cursor, i)
            mb = re.match(rb"BLOCK \d+ \(Multiplicity (\d+)\)", data[j : j + 100]) if j >= begin else None
            mr = re.match(rb"Root (\d+):", data[k : k + 100]) if k >= cursor else None
            require(mb and mr, "missing QD population state label")
            key = int(mb[1]), int(mr[1])
            require(key not in results, "duplicate QD population label")
            data.seek(i)
            data.readline()
            data.readline()
            values = []
            for atom in range(natoms):
                row = _POP.fullmatch(data.readline())
                require(row and int(row[1]) == atom, "incomplete or misnumbered Mulliken output")
                values.append([float(row[2]), float(row[3])])
            require(data.readline().strip().startswith(b"Sum of atomic charges"), "extra or missing atoms")
            results[key] = np.array(values)
            cursor = data.tell()
    return results


class _SpinBlocks:
    """Positional read for POSIX batches, with no shared cursor or mmap truncation."""

    def __init__(self, f, offset, n, dim):
        self._src = os.fdopen(os.dup(f.fileno()), "rb", buffering=0)
        self.offset = offset
        self.shape = (n, dim, dim)

    def __getitem__(self, i):
        n, d, _ = self.shape
        require(isinstance(i, int) and 0 <= i < n, "invalid QD spin block")
        data = pread_exact(self._src, self.offset + 8 * i * d * d, 8 * d * d)
        return np.frombuffer(data, dtype="<f8").reshape(d, d)

    def __del__(self):
        if hasattr(self, "_src"):
            self._src.close()


class QD:
    """Recover the supported unindexed QD-NEVPT2 layout from one completed job.

    Supply a path with matching .densities, .gbw and .out siblings. A
    .densitiesinfo file or ambiguous printed active window is an error.
    Construction checks the layout and active occupations for all states.
    State reads additionally verify the selected AO densities. Use
    ``open_states(path, qd=True)`` for guarded, reusable access.
    """

    def __init__(self, path, *, positional=False):
        self.data = Path(path).with_suffix(".densities")
        require(
            not self.data.with_suffix(".densitiesinfo").exists(),
            "QD recovery only for this unindexed profile",
        )
        self.out = self.data.with_suffix(".out")
        self.g = read(
            self.data.with_suffix(".gbw"), mapped=os.name == "nt", buffered=os.name != "nt", readonly=True
        )
        g = self.g
        g.require_state_source()
        entries = parse_output(self.out, "natorbs")
        reference = next(iter(entries.values()))
        first, stop = reference["first"], reference["last"] + 1
        require(0 <= first < stop <= g.n, "invalid printed QD active window")
        self.indices = np.arange(first, stop)
        self.indices.setflags(write=False)
        width = stop - first
        self.profile = f"QD-NEVPT2-active{width}-{g.n}"
        self.index = {}
        for i, (name, item) in enumerate(entries.items()):
            key = item["mult"], item["root"]
            expected = f"{self.data.stem}.mult.{key[0]}.iroot.{key[1]}.QD-NEVPT2.natorbs"
            require(
                key not in self.index
                and name == expected
                and (item["first"], item["last"]) == (first, stop - 1),
                "unexpected QD filename or active space",
            )
            self.index[key] = (i, name, np.array(item["values"]))
        n = len(self.index)
        m = g.n**2
        # This profile contains 162 additional words outside the AO and
        # active matrices. Reject unknown layouts even if a prefix fits.
        expected_bytes = 8 * ((4 * n + 6) * m + width**2 * n + 162)
        require(self.data.stat().st_size == expected_bytes, "unsupported QD record layout or file size")
        self.mull = populations(self.out, n, len(g.Z))
        require(list(self.mull) == list(self.index), "population labels disagree with saved QD orbital order")
        self.spin_offset = 8 * (2 * n + 2) * m
        self.active_offset = 8 * ((3 * n + 3) * m + 3)
        with stable_open(self.data) as (stream, stamp, check):
            require(stamp[2] == expected_bytes, "QD input size changed")
            if positional and os.name != "nt":
                self.A = np.frombuffer(
                    pread_exact(stream, self.active_offset, n * width**2 * 8), "<f8"
                ).reshape(n, width, width)
                self.R = _SpinBlocks(stream, self.spin_offset, n, g.n)
            else:
                self.A = np.memmap(
                    stream, mode="r", dtype="<f8", shape=(n, width, width), offset=self.active_offset
                )
                self.R = np.memmap(
                    stream, mode="r", dtype="<f8", shape=(n, g.n, g.n), offset=self.spin_offset
                )
        self.S = g.overlap()
        self.N = int(round(float(g.occ.sum())))
        self.Ca = g.C[0, :, first:stop].copy(order="C")
        self.Ca.setflags(write=False)
        ci = g.C[0, :, :first]
        self.core = 2 * ci @ ci.T
        self.starts = np.array([min(s.first for s in g.shells if s.atom == atom) for atom in range(len(g.Z))])
        require(
            np.max(abs(g.occ[0, :first] - 2), initial=0.0) < 1.0e-7
            and np.max(abs(g.occ[0, stop:]), initial=0.0) < 1.0e-7
            and abs(g.occ.sum() - self.N) < 1.0e-7,
            "unsupported core or virtual occupations",
        )
        # Verify every small block before allowing even a one-state export.
        require(
            np.isfinite(self.A).all() and np.max(abs(self.A - self.A.swapaxes(1, 2))) < 1.0e-9,
            "invalid QD active matrices",
        )
        self.nocc = np.linalg.eigvalsh(self.A)[:, ::-1]
        printed = np.array([row[2] for row in self.index.values()])
        require(
            np.max(abs(self.nocc - printed)) <= 5.01e-6
            and np.min(self.nocc) >= -1.0e-7
            and np.max(self.nocc) <= 2.0000001
            and np.max(abs(self.nocc.sum(1) + 2 * first - self.N)) < 1.0e-7,
            "QD active matrices do not reproduce the printed occupations and electron count",
        )

    def state(self, mult, root):
        """Return (summary, arrays) for a printed multiplicity and root.

        The electron matrix ``p`` combines core and active contributions. The
        spin matrix ``r`` comes from the saved AO block. Metric traces and
        per-atom Mulliken values must match the output. Offsets are in bytes.
        A missing state, asymmetric spin matrix or failed check raises ValueError.
        """
        key = (mult, root)
        require(key in self.index, "state absent from QD output")
        i, name, values = self.index[key]
        A = self.A[i]
        # Use the state-owned product as the result. Never mutate the shared core.
        P = self.Ca @ A @ self.Ca.T
        np.add(self.core, P, out=P)
        R = self.R[i]
        from .orca_kernels import symmetry_scan

        symmetric = symmetry_scan(R, strict=True)
        if symmetric is None:
            symmetric = np.isfinite(R).all() and np.max(abs(R - R.T)) < 1.0e-8
        require(symmetric, "corrupt QD spin matrix")

        def atom(di):
            return np.add.reduceat(np.einsum("ij,ji->i", di, self.S), self.starts)

        p, r = atom(P), atom(R)
        q = self.g.Z - p
        ref = self.mull[key]
        dq = float(np.max(abs(q - ref[:, 0])))
        dr = float(np.max(abs(r - ref[:, 1])))
        require(
            abs(p.sum() - self.N) < 1.0e-6 and abs(r.sum() - (mult - 1)) < 1.0e-6,
            f"QD trace mismatch for {key}",
        )
        require(max(dq, dr) <= 5.01e-7, f"QD Mulliken mismatch for {key} ({dq:.3g}, {dr:.3g})")
        summary = dict(
            mult=mult,
            root=root,
            trace_p=float(p.sum()),
            trace_r=float(r.sum()),
            active_offset=self.active_offset + i * A.nbytes,
            spin_offset=self.spin_offset + i * self.g.n**2 * 8,
            max_charge_error=dq,
            max_spin_error=dr,
            max_occupation_error=float(max(abs(self.nocc[i] - values))),
            nocc=self.nocc[i].tolist(),
            printed_Nocc=values.tolist(),
            orbital_file=name,
        )
        return summary, dict(
            p=P, r=R, active_density=A, active_indices=self.indices.copy(), atomic_charges=q, atomic_spin=r
        )

    def check_natorbs(self, summary, fields):
        """Check the selected natural orbitals against the active density and AO metric.

        Update the summary with rotation error and raw-vector discrepancies.
        An inconsistent geometry, basis or rotation raises ValueError. Raw
        vector differences are reported without changing the recovered occupations.
        """
        x = read(
            self.data.with_name(summary["orbital_file"]),
            mapped=os.name == "nt",
            buffered=os.name != "nt",
            readonly=True,
        )
        same_basis = len(x.shells) == len(self.g.shells) and all(
            (a.atom, a.l, a.first) == (b.atom, b.l, b.first)
            and np.array_equal(a.exp, b.exp)
            and np.array_equal(a.coef, b.coef)
            for a, b in zip(self.g.shells, x.shells)
        )
        require(
            same_basis
            and x.C.shape == self.g.C.shape
            and np.array_equal(x.xyz, self.g.xyz)
            and np.array_equal(x.Z, self.g.Z),
            "mismatched QD natural orbitals",
        )
        u = self.Ca.T @ self.S @ x.C[0][:, self.indices]
        residual = float(np.max(abs(u.T @ fields["active_density"] @ u - np.diag(summary["nocc"]))))
        require(
            np.max(abs(u.T @ u - np.eye(len(self.indices)))) < 1.0e-7 and residual < 1.0e-7,
            f"natural orbitals inconsistent with QD density ({residual:.3g})",
        )
        raw = x.raw_vector1[0, self.indices]
        summary.update(
            max_rotation_error=residual,
            raw_active=raw.tolist(),
            mismatched_indices=self.indices[abs(raw - summary["printed_Nocc"]) > 5.01e-6].tolist(),
        )
