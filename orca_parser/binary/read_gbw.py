"""ORCA orbital containers / indexed state data extraction. Read-only, no executable or ORCA dependency."""

from pathlib import Path
import argparse, json, os, sys

if __name__ == "__main__":
    os.environ.setdefault("MKL_NUM_THREADS", "3")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
import numpy as np
from .gbw import read, require, KINDS
from .orbital_checks import check_output, check_parent, paired_weights
from .fields import axes_for, sample, cube, stream_cubes
from .density_reader import read_index, checked_matrix
from .orca_io import atomic_output, staged, guard
from .orbital_checks import output_for

from .orca_core import ids


def add_pair_options(p):
    src = p.add_mutually_exclusive_group()
    src.add_argument("--out", type=Path, help="ORCA text with pair list, or N(occ) for .natorbs extract")
    src.add_argument("--first-particle", type=int, help="Zero-based first particle MO for mirrored weights")
    p.add_argument("--threshold", type=float, help="Only with --first-particle (default .001)")


def nto_list(g, args):
    require(g.kind == "nto", "pairing requires an NTO file")
    if args.first_particle is not None:
        return paired_weights(
            g,
            args.first_particle,
            0 if args.channel is None else args.channel,
            0.001 if args.threshold is None else args.threshold,
        )
    require(
        args.threshold is None and args.channel is None,
        "channel and threshold are determined by the output unless using --first-particle",
    )
    return check_output(g, args.out)


def emit(data):
    print(json.dumps(data, indent=2, allow_nan=False))
    if not data.get("ok", True):
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--kind", choices=("auto",) + KINDS, default="auto", help="Semantic override only")
    parser.add_argument("--allow-ghosts", action="store_true", help="Also allow zero nuclear charge")
    sub = parser.add_subparsers(dest="action", required=True)
    info = sub.add_parser("info", help="Show GBW metadata, optionally with requested MOs")
    info.add_argument("--mo", type=ids)
    info.add_argument("--roots", action="store_true")
    info.add_argument("--fast", action="store_true", help="Skip full coefficient scan")
    pairs = sub.add_parser("pairs", help="Check and list NTO pairs")
    add_pair_options(pairs)
    pairs.add_argument("--channel", type=int)
    verify = sub.add_parser("verify", help="Compare with text and/or the original GBW metric")
    verify.add_argument("--out", type=Path)
    verify.add_argument("--parent", type=Path)
    for label, help_ in [
        ("extract", "Selected or full C, vectors, nuclei, and basis to NPZ"),
        ("state", "One indexed AO density pair to NPZ"),
        ("grid", "MO amplitudes and optional spin sampled from selected MOs"),
    ]:
        op = sub.add_parser(label, help=help_)
        op.add_argument("dest", type=Path)
        if label != "extract":
            op.add_argument("--mult", type=int, required=label == "state")
            op.add_argument("--root", type=int, default=None)
        if label != "state":
            which = op.add_mutually_exclusive_group(required=label == "grid")
            which.add_argument("--mo", type=ids, help="Zero-based inclusive indices, e.g. 2,3 or 2:7")
            which.add_argument("--pair", type=int, help="One-based NTO pair number")
            add_pair_options(op)
            op.add_argument(
                "--channel", type=int, help="0 spatial/alpha, 1 beta. Default all in extract, 0 in grid"
            )
        if label == "grid":
            op.add_argument("--step", type=float, default=0.14, help="bohr")
            op.add_argument("--radius", type=float, default=11.2, help="half-width, bohr")
            op.add_argument("--center-atom", type=int, help="Zero based; default is geometric center")
            fmt = op.add_mutually_exclusive_group()
            fmt.add_argument("--cube", action="store_true", help="Also write individual .cube files")
            fmt.add_argument(
                "--cube-only", action="store_true", help="Stream CUBEs directly without generating fields.npz"
            )
            op.add_argument("--spin-only", action="store_true", help="Omit MO cubes")
    args = parser.parse_args()
    refs = [args.file]
    if args.action == "state" or (args.action == "grid" and args.mult is not None and args.root is not None):
        refs.extend(args.file.with_suffix(x) for x in (".densities", ".densitiesinfo"))
    if getattr(args, "out", None) is not None:
        refs.append(args.out)
    elif (args.action == "pairs" or getattr(args, "pair", None) is not None) and args.first_particle is None:
        refs.append(output_for(args.file))
    with guard(refs) as validate:
        execute(args, validate)


def execute(args, validate):
    g = read(
        args.file,
        kind=args.kind,
        mapped=os.name == "nt",
        buffered=os.name != "nt",
        readonly=True,
        allow_ghosts=args.allow_ghosts,
        check=not getattr(args, "fast", False),
    )
    if args.action == "pairs":
        emit(nto_list(g, args))
        return
    if args.action == "verify":
        results = {}
        if args.out is not None or args.parent is None:
            results["text"] = check_output(g, args.out)
        if args.parent is not None:
            require(not args.file.samefile(args.parent), "parent must be a separate original GBW")
            parent = read(args.parent, mapped=True, allow_ghosts=args.allow_ghosts)
            results["parent_check"] = check_parent(g, parent)
            if g.kind == "natorbs" and "text" in results and len(parent.C) == 1:
                t = results["text"]
                k = t["last"]
                t.update(
                    parent_last_raw=float(parent.raw_vector1[0, k]),
                    last_matches_parent=bool(g.raw_vector1[0, k] == parent.raw_vector1[0, k]),
                )
        emit(dict(source=g.source.name, kind=g.kind, ok=all(x["ok"] for x in results.values()), **results))
        return
    if args.action == "info":
        data = dict(
            source=g.source.name,
            kind=g.kind,
            profile=g.profile,
            layout=g.layout,
            natoms=len(g.Z),
            shells=len(g.shells),
            nAO=g.n,
            nsets=len(g.C),
            elements=g.Z.tolist(),
            ghost_centers=np.flatnonzero(g.ghosts).tolist(),
            vector_names=g.vector_names,
            full_coefficient_scan=g.checked,
            opaque_trailing_bytes=g.trailing_bytes,
        )
        k1, k2 = g.vector_names
        if k1 == "occupations":
            data["occupation_sums"] = g.occ.sum(1).tolist()
        if args.mo is not None:
            require(min(args.mo) >= 0 and max(args.mo) < g.n, "invalid MO indices")
            if g.kind in ("gbw", "qro"):
                k1, k2 = "occ", "energy_Eh"
            data["MO"] = [
                {"index": i, k1: g.occ[:, i].tolist(), k2: g.energy[:, i].tolist()} for i in args.mo
            ]
        if args.roots:
            g.require_state_source()
            idx = read_index(g.source)
            data["roots"] = {
                k: sorted(x.root for x in idx.values() if x.mult == k and x.channel == "r")
                for k in sorted(set(q.mult for q in idx.values() if q.mult is not None))
            }
        print(json.dumps(data, indent=2))
        return
    d = args.dest
    pair_meta = {}
    occupation_check = None
    if args.action in ("extract", "grid"):
        if args.pair is not None:
            pairs = nto_list(g, args)
            require(pairs["ok"], "NTO weights disagree with output; inspect via verify")
            require(1 <= args.pair <= len(pairs["pairs"]), "invalid NTO pair number")
            pair = pairs["pairs"][args.pair - 1]
            args.mo = [pair["hole"], pair["particle"]]
            args.channel = pair["channel"]
            pair_meta = dict(nto_pair=pair, source_of_pairs=pairs["source_of_pairs"])
        else:
            if args.out is not None:
                require(
                    args.action == "extract" and g.kind == "natorbs",
                    "--out without --pair is only supported for .natorbs extraction",
                )
                occupation_check = check_output(g, args.out)
            require(args.first_particle is None and args.threshold is None, "pair options require --pair")
        if args.channel is not None:
            require(0 <= args.channel < len(g.C), "invalid channel")
        if args.mo is not None:
            require(min(args.mo) >= 0 and max(args.mo) < g.n, "invalid MO indices")
    if args.action == "grid" and args.channel is None:
        args.channel = 0
    if args.action == "extract":
        require(d.suffix == ".npz", "use .npz")
        with atomic_output(d, validate=validate) as handle:
            g.save(
                handle,
                args.mo,
                args.channel,
                nto_pair=pair_meta.get("nto_pair"),
                occupation_check=occupation_check,
            )
        if occupation_check is not None:
            emit(dict(occupation_check, saved=str(d)))
        if pair_meta:
            emit(pair_meta)
        return
    require((args.mult is None) == (args.root is None), "give both --mult and --root for an explicit state")
    if args.action == "state":
        g.require_state_source()
        require(d.suffix == ".npz", "use .npz")
        idx = read_index(g.source)
        key = f"Tdens-CAS.mult.{args.mult}.root.{args.root}"
        p, r = (checked_matrix(idx[key + "." + ch]) for ch in ("p", "r"))
        S = g.overlap()
        require(p.shape == S.shape == r.shape, "density / metric dimension mismatch")
        n, t = (float(np.einsum("ij,ji->", D, S)) for D in (p, r))
        require(abs(n - g.occ.sum()) < 1e-6 and abs(t - args.mult + 1) < 1e-6, "inconsistent density traces")
        with atomic_output(d, validate=validate) as handle:
            from .orca_npz import savez_compressed

            savez_compressed(
                handle, p=p, r=r, mult=args.mult, root=args.root, trace_p=n, trace_r=t, xyz_bohr=g.xyz, Z=g.Z
            )
        print(json.dumps(dict(name=key, N=n, spin=t)))
        return
    require(not d.exists(), "grid needs a new destination directory")
    require(
        not args.spin_only or ((args.cube or args.cube_only) and args.mult is not None),
        "--spin-only requires --cube or --cube-only and an explicit state",
    )
    if args.center_atom is not None:
        require(0 <= args.center_atom < len(g.xyz), "invalid center atom")
    center = None if args.center_atom is None else g.xyz[args.center_atom]
    axes = axes_for(g, args.step, args.radius, center)
    with staged(d, directory=True, validate=validate) as tmp:
        report = write_grid(args, g, axes, tmp, pair_meta)
    print(json.dumps(report))


def write_grid(args, g, axes, d, pair_meta):
    if args.cube_only:
        metrics = stream_cubes(g, args.mo, axes, d, args.mult, args.root, args.channel, args.spin_only)
        report = dict(
            source=g.source.name,
            kind=g.kind,
            **pair_meta,
            shape=(*map(len, axes), len(args.mo)),
            step_bohr=args.step,
            mo=args.mo,
            channel=args.channel,
            **metrics,
        )
        (d / "sampling.json").write_text(json.dumps(report, indent=2))
        return report
    require(len(axes[0]) ** 3 * (16 * len(args.mo) + 64) < 5e9, "grid too large, export fewer orbitals")
    fields = sample(g, args.mo, axes, args.mult, args.root, args.channel)
    d.mkdir(parents=True)
    np.savez(d / "fields.npz", **fields)
    psi = fields["mo"].reshape(-1, len(args.mo))
    report = dict(
        source=g.source.name,
        kind=g.kind,
        **pair_meta,
        shape=fields["mo"].shape,
        step_bohr=args.step,
        mo=args.mo,
        channel=args.channel,
        norm2=(np.einsum("ij,ij->j", psi, psi, dtype="f8") * args.step**3).tolist(),
    )
    if args.cube and not args.spin_only:
        for j, k in enumerate(args.mo):
            cube(
                d / f"mo_{k}_ch{args.channel}.cube",
                g,
                axes,
                fields["mo"][:, :, :, j],
                f"MO {k} channel {args.channel}, signed amplitude",
            )
    if args.mult is not None:
        r = fields["spin"]
        report.update(
            mult=args.mult,
            root=args.root,
            trace=fields["spin_trace"],
            grid_spin=r.sum(dtype=float) * args.step**3,
        )
        if args.cube:
            cube(
                d / f"spin_m{args.mult}_r{args.root}.cube",
                g,
                axes,
                r,
                f"Spin alpha-beta, mult {args.mult}, root {args.root}",
            )
    (d / "sampling.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError, np.linalg.LinAlgError) as exc:
        sys.exit("GBW: " + str(exc))
