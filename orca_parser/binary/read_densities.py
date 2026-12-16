"""Standalone ORCA density extraction. Python 3.10+, NumPy. Read-only inputs."""

from pathlib import Path
import argparse
import json
import sys
import threading
import numpy as np
from .gbw import read, require
from .density_reader import read_container, checked_matrix
from .qd_density import QD
from .orca_io import atomic_output, guard
import os


def trace(d, s):
    """Compute the metric trace Tr(D S) for a density and matching AO overlap."""
    return float(np.einsum("ij,ji->", d, s))


def verify_index(path, allow_ghosts=False):
    """Check indexed matrices against the parent GBW and return trace and SCF residuals.

    The caller must guard the files for the duration of the scan. Invalid
    layouts raise ValueError. Inspect ``ok`` for numerical agreement.
    """
    path = Path(path)
    blocks = read_container(path, pinned=True)
    g = read(
        path.with_suffix(".gbw"),
        mapped=os.name == "nt",
        buffered=os.name != "nt",
        readonly=True,
        allow_ghosts=allow_ghosts,
    )
    S = g.overlap()
    N = float(g.occ.sum())
    out = dict(
        name=path.stem,
        nAO=g.n,
        blocks=len(blocks),
        root_pairs=0,
        record_bytes=(path.with_suffix(".densitiesinfo").stat().st_size - 516) // len(blocks),
    )
    scf = {}
    errors = []
    for block in blocks.values():
        require(block.n == g.n, "GBW and density dimensions differ")
        d = checked_matrix(block)
        if block.family == 1:
            scf[block.channel] = d
        if block.channel == "p":
            errors.append(abs(trace(d, S) - N))
        if block.channel == "r" and block.mult is not None:
            errors.append(abs(trace(d, S) - (block.mult - 1)))
            out["root_pairs"] += 1
        if block.family == 1 and block.channel == "r":
            errors.append(abs(trace(d, S) - (block.scf_mult - 1)))
    if scf:
        total = scf["P0"]
        if "P1" in scf:
            total = total + scf["P1"]
            err = float(np.max(abs(scf["r"] - (scf["P0"] - scf["P1"]))))
        else:
            err = 0.0
        out.update(
            scf_channels=2 if "P1" in scf else 1, max_scf_error=max(err, float(np.max(abs(scf["p"] - total))))
        )
    out["max_trace_error"] = max(errors)
    out["ok"] = bool(out["max_trace_error"] < 1.0e-6 and out.get("max_scf_error", 0.0) < 1.0e-8)
    return out


# Only private temporary arrays are pooled. Each thread retains at most one
# buffer across projections, including when the caller creates many spaces.
_ao_scratch = threading.local()
_MAX_SCRATCH_BYTES = 8 * 1024 * 1024


class ActiveSpace:
    """Prepare an inclusive zero-based MO window for indexed CAS projection.

    Use the parent GBW and AO metric S. Orbitals below the window form
    the doubly occupied core. The selected range must accommodate the
    remaining electrons.
    """

    def __init__(self, g, S, first, last):
        require(0 <= first <= last < g.n and len(g.C) == 1, "invalid active range or GBW")
        self.indices = np.arange(first, last + 1)
        self.ca = g.C[0, :, first : last + 1].copy(order="C")
        self.ca.setflags(write=False)
        self.Y = S @ self.ca
        ci = g.C[0, :, :first]
        self.core = 2 * ci @ ci.T
        self.nel = float(g.occ.sum()) - 2 * first
        require(0 <= self.nel <= 2 * len(self.indices), "electron count outside this window")

    def project(self, p, r, *, rotations=False):
        """Project AO electron and spin densities into the same active basis.

        Return both active matrices, occupations, AO natural-orbital coefficients
        and the maximum AO reconstruction error. ``rotations=True`` adds active
        eigenvector columns. Call ``validate_rotation`` for deterministic signs.
        A window unable to reproduce both original densities raises ValueError.
        """
        a = self.Y.T @ p @ self.Y
        b = self.Y.T @ r @ self.Y
        require(
            np.max(abs(a - a.T)) < 1.0e-7 and np.max(abs(b - b.T)) < 1.0e-7,
            "projected density is not symmetric",
        )
        # Keep both complete AO reconstruction checks, using one private work
        # array for charge and then spin. The same space can serve many threads.
        # Check out the buffer before any operation can reenter this method.
        work = _ao_scratch.__dict__.pop("work", None)
        if work is None or work.shape != self.core.shape or work.dtype != self.core.dtype:
            work = np.empty_like(self.core)
        np.matmul(self.ca @ a, self.ca.T, out=work)
        np.add(self.core, work, out=work)
        np.subtract(work, p, out=work)
        np.abs(work, out=work)
        pmax = work.max()
        np.matmul(self.ca @ b, self.ca.T, out=work)
        np.subtract(work, r, out=work)
        np.abs(work, out=work)
        residual = float(np.maximum(pmax, work.max()))
        if work.nbytes <= _MAX_SCRATCH_BYTES:
            _ao_scratch.work = work
        require(
            residual < 1.0e-7 and abs(np.trace(a) - self.nel) < 1.0e-6,
            f"selected space cannot reproduce both AO densities ({residual:.3g})",
        )
        values, vectors = np.linalg.eigh((a + a.T) * 0.5)
        require(values[0] >= -1.0e-7 and values[-1] <= 2 + 1.0e-7, "invalid natural occupations")
        result = dict(
            active_indices=self.indices,
            active_density=a,
            active_spin=b,
            nocc=values[::-1],
            natural_coefficients=self.ca @ vectors[:, ::-1],
            max_ao_residual=residual,
        )
        if rotations:
            result["rotation"] = vectors[:, ::-1]
        return result


def project_qd(bundle, y, record, arrays):
    """Project the AO spin matrix with the same metric as the active charge."""
    a = arrays["active_density"]
    require(np.max(abs(y.T @ arrays["p"] @ y - a)) <= 1e-9, "QD charge projection mismatch")
    b = y.T @ arrays["r"] @ y
    arrays["active_spin"] = b
    residual = np.max(abs(arrays["r"] - bundle.Ca @ ((b + b.T) * 0.5) @ bundle.Ca.T))
    require(residual <= 1e-9, "QD spin reconstruction mismatch")
    values, vectors = np.linalg.eigh((a + a.T) * 0.5)
    require(np.max(abs(values[::-1] - record["nocc"])) <= 1e-10, "QD occupation mismatch")
    arrays["rotation"] = vectors[:, ::-1]
    record["nocc"] = values[::-1].tolist()


def validate_rotation(record, arrays):
    """Keep descending occupations and a deterministic sign per eigenvector."""
    a, b, u = (arrays[key] for key in ("active_density", "active_spin", "rotation"))
    signs = np.sign(u[np.argmax(abs(u), axis=0), np.arange(len(u))])
    u *= signs
    if "natural_coefficients" in arrays:
        arrays["natural_coefficients"] *= signs
    require(
        np.max(abs(u.T @ u - np.eye(len(u)))) <= 1e-12
        and np.max(abs(a - (u * record["nocc"]) @ u.T)) <= 1e-10,
        "invalid active rotation",
    )
    require(
        np.max(abs(b - b.T)) <= 1e-9 and abs(b.trace() - (record["mult"] - 1)) <= 1e-6, "invalid active spin"
    )
    arrays["active_spin"] = (b + b.T) * 0.5


def save(path, validate=None, **fields):
    """Write named arrays to a new .npz file after optional pre-publication validation."""
    require(path.suffix.lower() == ".npz", "use a new .npz destination")
    with atomic_output(path, validate=validate) as target:
        from .orca_npz import savez_compressed

        savez_compressed(target, **fields)


def execute(args):
    """Pin the files required by the selected density profile for one command."""
    src = args.file.with_suffix(".densities")
    files = [src, src.with_suffix(".out" if args.qd else ".densitiesinfo")]
    if args.qd or args.action in ("state", "verify"):
        files.append(src.with_suffix(".gbw"))
    with guard(files) as validate:
        return _execute(args, validate)


def _execute(args, validate):
    path = args.file
    require(
        path.suffix.lower() in {".gbw", ".densities", ".densitiesinfo"}, "expected a GBW or density container"
    )
    src = path.with_suffix(".densities")
    if args.qd:
        require(not getattr(args, "active", None), "QD profile fixes the active window")
        require(args.action != "matrix" and not args.allow_ghosts, "QD recovery uses state, list or verify")
        b = QD(src, positional=True)
        report = dict(source=src.name, profile=b.profile, states=len(b.index))
        if args.action == "list":
            return dict(
                report,
                labels=[dict(mult=m, root=t) for m, t in b.index],
                scope="Active density eigenvalues checked. Run verify to test all AO spin and charge populations.",
            )
        if args.action == "state":
            rec, fields = b.state(args.mult, args.root)
            if args.check_natorbs:
                b.check_natorbs(rec, fields)
            save(
                args.dest,
                validate,
                source=src.name,
                profile=b.profile,
                reference=b.out.name,
                xyz_bohr=b.g.xyz,
                Z=b.g.Z,
                **rec,
                **fields,
            )
            return dict(report, saved=str(args.dest), **rec)
        states = []
        for key in b.index:
            res, fields = b.state(*key)
            if args.check_natorbs:
                b.check_natorbs(res, fields)
            states.append(res)
        for key in ("max_charge_error", "max_spin_error", "max_occupation_error", "max_rotation_error"):
            if key in states[0]:
                report[key] = max(rec[key] for rec in states)
        if args.check_natorbs:
            report["raw_vector_disagreements"] = sum(bool(rec["mismatched_indices"]) for rec in states)
        report["ok"] = True
        return report
    require(not getattr(args, "check_natorbs", False), "--check-natorbs requires --qd")
    if args.action == "verify":
        return verify_index(src, args.allow_ghosts)
    blocks = read_container(src)
    if args.action == "list":
        return dict(
            source=src.name,
            blocks=[
                dict(
                    name=b.name,
                    offset=b.offset,
                    dimension=b.n,
                    channel=b.channel,
                    mult=b.mult,
                    root=b.root,
                    family=b.family,
                    code=b.code,
                )
                for b in blocks.values()
            ],
        )
    if args.action == "matrix":
        key = args.name if args.name in blocks else src.stem + "." + args.name
        require(key in blocks, "unknown matrix name, see list")
        b = blocks[key]
        save(
            args.dest,
            validate,
            source=src.name,
            name=b.name,
            offset=b.offset,
            channel=b.channel,
            family=b.family,
            code=b.code,
            matrix=checked_matrix(b),
        )
        return dict(saved=str(args.dest), name=b.name, dimension=b.n, offset=b.offset)
    g = read(src.with_suffix(".gbw"), mapped=os.name == "nt", buffered=os.name != "nt", readonly=True)
    g.require_state_source()
    k = f"Tdens-CAS.mult.{args.mult}.root.{args.root}"
    require(k + ".p" in blocks and k + ".r" in blocks, "missing indexed CAS state")
    S = g.overlap()
    p, r = (checked_matrix(blocks[k + "." + suffix]) for suffix in ("p", "r"))
    require(p.shape == S.shape, "density / metric dimension mismatch")
    a, b = trace(p, S), trace(r, S)
    require(abs(a - g.occ.sum()) < 1.0e-6 and abs(b - args.mult + 1) < 1.0e-6, "wrong CAS traces")
    rec = dict(source=src.name, profile="indexed CAS", mult=args.mult, root=args.root, trace_p=a, trace_r=b)
    extra = {}
    if args.active:
        window = args.active.split(":")
        require(len(window) == 2, "give the inclusive active window, e.g. 2:7")
        extra = ActiveSpace(g, S, *map(int, window)).project(p, r)
    save(args.dest, validate, p=p, r=r, Z=g.Z, xyz_bohr=g.xyz, **rec, **extra)
    if extra:
        rec.update(nocc=extra["nocc"].tolist(), max_ao_residual=extra["max_ao_residual"])
    return dict(saved=str(args.dest), **rec)


def main():
    """Inspect or export density data, returning status 2 on a failed verification."""
    cli = argparse.ArgumentParser(
        prog="python -m orca_parser.binary.read_densities",
        description="Read a .densities and .densitiesinfo pair or recover unindexed QD-NEVPT2\n"
        "states. Keep the original GBW for state extraction and verification.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples\n"
            "  %(prog)s run.densities list\n"
            "  %(prog)s run.densities matrix charge.npz --name scfp\n"
            "  %(prog)s run.gbw state state.npz --mult 3 --root 0 --active 2:7\n"
            "  %(prog)s run.gbw --qd verify --check-natorbs"
        ),
    )
    cli.add_argument(
        "file", type=Path, help="Path to .gbw, .densities or .densitiesinfo identifying the calculation."
    )
    profile = cli.add_mutually_exclusive_group()
    profile.add_argument(
        "--qd",
        action="store_true",
        help="Use the matching .out and GBW to recover unindexed states. Applies to list, state and verify.",
    )
    profile.add_argument(
        "--allow-ghosts",
        action="store_true",
        help="Accept ghost centers with zero nuclear charge during indexed verification.",
    )
    actions = cli.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="List index names and offsets or recovered QD state labels.")
    for action, description in (
        ("matrix", "Export one named indexed AO matrix."),
        ("state", "Export the charge and spin matrices for one indexed CAS or recovered QD state."),
        (
            "verify",
            "Check all indexed matrices and traces or validate QD states against printed populations.",
        ),
    ):
        cmd = actions.add_parser(action, help=description, description=description)
        if action != "verify":
            cmd.add_argument("dest", type=Path, help="New .npz file for the selected data.")
        if action == "state":
            cmd.add_argument(
                "--active",
                metavar="FIRST:LAST",
                help="Project indexed CAS densities onto a zero-based inclusive MO range, e.g. 2:7. Omit with --qd.",
            )
            cmd.add_argument("--mult", type=int, required=True, help="Spin multiplicity shown by list.")
            cmd.add_argument("--root", type=int, required=True, help="Source root number shown by list.")
        if action == "matrix":
            cmd.add_argument(
                "--name", required=True, help="Use an exact name from list or a suffix such as scfp."
            )
        else:
            cmd.add_argument(
                "--check-natorbs",
                action="store_true",
                help="With --qd, check rotations against corresponding .natorbs files and report raw metadata mismatches.",
            )
    report = execute(cli.parse_args())
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report.get("ok", True):
        raise SystemExit(2)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, OSError, np.linalg.LinAlgError) as exc:
        sys.exit("Densities: " + str(exc))
