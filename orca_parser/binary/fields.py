"""Independent post-processing of real molecular orbital samples, in bohr."""

from pathlib import Path
from contextlib import contextmanager, ExitStack
import numpy as np
from .separable import validate, slabs
from .gbw import require
from .density_reader import read_index


def axes_for(g, step=0.17, radius=8.5, center=None):
    """Return three equally spaced Cartesian axes in bohr.

    The center defaults to the mean atomic position. Round the requested
    radius to whole grid steps on either side of the center.
    """
    require(step > 0 and radius > step and radius / step <= 300, "invalid grid")
    center = g.xyz.mean(0) if center is None else np.array(center)
    axis = step * np.arange(-round(radius / step), round(radius / step) + 1)
    return np.stack([axis + c for c in center])


def orbital_grids(g, ids, axes, channel=0):
    """Evaluate real float64 orbital amplitudes with shape [x, y, z, MO].

    Pass three coordinate axes in bohr and distinct zero-based MO indices
    in the desired order. Amplitudes are in bohr to the power -3/2.
    """
    ids = list(ids)
    validate(g, ids, axes, channel)
    result = np.empty((*map(len, axes), len(ids)), dtype=np.float64)
    for sl, values in slabs(g, ids, axes, channel):
        result[sl] = values
    return result


def spin_weights(g, ids, mult, root):
    """Return the spin trace, omitted norm and MO spin matrix for indexed CAS.

    The selected zero-based columns must span the saved spin density and
    the trace must agree with multiplicity minus one. Violations raise ValueError.
    """
    if hasattr(g, "require_state_source"):
        g.require_state_source()
    require(len(g.C) == 1, "SA real, common spatial orbitals required")
    name = f"Tdens-CAS.mult.{mult}.root.{root}.r"
    block = read_index(g.source)[name]
    D = block.matrix()
    require(D.shape == (g.n, g.n) and np.max(np.abs(D - D.T)) < 1e-7, "invalid spin density")
    inv = np.linalg.inv(g.C[0])
    T = inv @ D @ inv.T
    ix = np.ix_(ids, ids)
    W = T[ix].copy()
    tr = np.trace(T)
    T[ix] = 0
    tail = np.linalg.norm(T)
    require(
        abs(tr - mult + 1) < 1e-6 and tail < 1e-7,
        "spin matrix inconsistent with orbitals or selected window incomplete",
    )
    return tr, tail, W


def contract(grids, W):
    """Evaluate the quadratic form of W over the final orbital axis of the grid."""
    a = grids.reshape(-1, len(W))
    return np.einsum("ij,ij->i", a @ W, a).reshape(grids.shape[:-1])


def root_spin(g, ids, grids, mult, root):
    """Return the alpha-minus-beta density, trace, omitted norm and MO weights.

    Use amplitudes in the order of ``ids``. The resulting grid is in
    electrons per cubic bohr.
    """
    tr, tail, W = spin_weights(g, ids, mult, root)
    return contract(grids, W), tr, tail, W


@contextmanager
def cube_writer(path, g, axes, label):
    """Yield an append function for consecutive x planes of one new CUBE file.

    Provide three uniform axes in bohr and blocks in x, y, z order.
    An incomplete field raises ValueError on normal exit. Use a staged
    destination if partial files must never be visible.
    """
    nx, ny, nz = map(len, axes)
    with Path(path).open("x", encoding="ascii", newline="\n", buffering=1 << 20) as f:
        f.write(f"{label}\nCoordinates in bohr. Outer X middle Y inner Z. Atomic units.\n")

        def triple(x):
            return "".join(f"{v:16.10f}" for v in x)

        f.write(f"{len(g.Z):5d}" + triple(a[0] for a in axes) + "\n")
        for i, a in enumerate(axes):
            f.write(f"{len(a):5d}" + triple(np.eye(3)[i] * (a[1] - a[0])) + "\n")
        for z, q, r in zip(g.Z, g.charge, g.xyz):
            f.write(f"{(0 if q == 0 else z):5d}{q:14.8f}" + triple(r) + "\n")
        # Format the whole Z row in C, retaining the last (short) line.
        row_fmt = "".join("% .7E" + ("\n" if j % 6 == 0 or j == nz else " ") for j in range(1, nz + 1))
        count = 0

        def append(block):
            nonlocal count
            require(
                block.ndim == 3 and block.shape[1:] == (ny, nz) and count + len(block) <= nx,
                "unexpected CUBE block shape",
            )
            for plane in block:
                for row in plane:
                    f.write(row_fmt % tuple(row.tolist()))
            count += len(block)

        yield append
        require(count == nx, "incomplete CUBE")


def cube(path, g, axes, data, label):
    """One real volumetric field per file. Positive counts mean bohr. z fastest."""
    require(data.shape == tuple(map(len, axes)), "shape mismatch")
    with cube_writer(path, g, axes, label) as append:
        append(data)


def stream_cubes(g, ids, axes, dest, mult=None, root=0, channel=0, spin_only=False):
    """Bounded-memory CUBE export, preserving the float32 rounding of saved fields."""
    ids = list(ids)
    validate(g, ids, axes, channel)
    require(not spin_only or mult is not None, "spin-only export requires a state")
    if mult is not None:
        tr, _, W = spin_weights(g, ids, mult, root)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    norm = np.zeros(len(ids))
    spin_sum = 0.0
    with ExitStack() as stack:
        writers = []
        if not spin_only:
            for k in ids:
                writers.append(
                    stack.enter_context(
                        cube_writer(
                            dest / f"mo_{k}_ch{channel}.cube",
                            g,
                            axes,
                            f"MO {k} channel {channel}, signed amplitude",
                        )
                    )
                )
        if mult is not None:
            write_spin = stack.enter_context(
                cube_writer(
                    dest / f"spin_m{mult}_r{root}.cube", g, axes, f"Spin alpha-beta, mult {mult}, root {root}"
                )
            )
        for _, v in slabs(g, ids, axes, channel):
            plane = v.astype("f4")
            psi = plane.reshape(-1, len(ids))
            norm += np.einsum("ij,ij->j", psi, psi, dtype="f8")
            for k, write in enumerate(writers):
                write(plane[..., k])
            if mult is not None:
                spin = contract(v, W).astype("f4")
                write_spin(spin)
                spin_sum += spin.sum(dtype="f8")
    dv = float(abs(np.prod([axis[1] - axis[0] for axis in axes])))
    report = dict(norm2=(norm * dv).tolist())
    if mult is not None:
        report.update(mult=mult, root=root, trace=float(tr), grid_spin=float(spin_sum * dv))
    return report


def sample(g, ids, axes, mult=None, root=0, channel=0):
    """Return float32 MO grids and optional indexed CAS spin density on axes in bohr.

    MO index and channel are zero-based. The orbital axis comes last.
    Supplying ``mult`` selects the source spin record for that multiplicity
    and root. Use ``stream_cubes`` to avoid retaining full grids.
    """
    ids = list(ids)
    validate(g, ids, axes, channel)
    if mult is not None:
        tr, tail, W = spin_weights(g, ids, mult, root)
    shape = tuple(map(len, axes))
    fields = dict(
        axes_bohr=axes,
        xyz_bohr=g.xyz,
        Z=g.Z,
        mo_indices=np.asarray(ids),
        mo=np.empty((*shape, len(ids)), dtype="f4"),
        channel=channel,
    )
    fields[getattr(g, "vector_names", ("occupations",))[0]] = g.occ[channel, ids]
    if hasattr(g, "kind"):
        fields.update(kind=g.kind, ghost_mask=g.ghosts, nuclear_charges=g.charge)
    if mult is not None:
        fields.update(
            spin=np.empty(shape, dtype="f4"),
            mult=mult,
            root=root,
            spin_trace=tr,
            spin_omitted_norm=tail,
            spin_mo=W,
        )
    for sl, values in slabs(g, ids, axes, channel):
        fields["mo"][sl] = values
        if mult is not None:
            fields["spin"][sl] = contract(values, W)
    return fields
