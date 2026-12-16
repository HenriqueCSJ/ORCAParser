"""Adapt checked GBW arrays to the Parser's saved-wavefunction contract."""

from collections import Counter
from pathlib import Path

import numpy as np

from ..native_wavefunction import _components, _ELEMENTS, _saved_records, classify_density_name
from .orca_batch import checked_read
from .orca_core import __version__, require
from .orca_io import guard

FIELD_ORBITALS = {"gbw", "qro", "uno", "loc", "natorbs"}
_PRECISION = {"representation": "float64", "source": "orca_binary", "printed_rounding": False}


def density_records(menu):
    """Return classified scalar AO records for a density summary.

    Indexed names retain their file spelling. Recovered QD states use
    synthetic identifiers marked ``recovered=True`` for field selection.
    """
    if not menu["qd"]:
        return [record for name in menu["matrices"] if (record := classify_density_name(name))]
    records = []
    for state in menu["states"]:
        mult, root = state["mult"], state["root"]
        for token, kind in (("p", "electron-density"), ("r", "spin-density")):
            # These are API identifiers for recovered states, never index names.
            records.append(
                dict(
                    name=f"QD-NEVPT2.mult.{mult}.iroot.{root}.{token}",
                    kind=kind,
                    multiplicity=mult,
                    root=root,
                    root_token="iroot",
                    storage_token=token,
                    method_token="QD-NEVPT2",
                    scope="state_specific",
                    state_kind="spin_free",
                    recovered=True,
                )
            )
    return records


def _basis(g):
    atoms, definitions, assignments, rows = [], [], [], []
    for i, (z, charge, xyz) in enumerate(zip(g.Z, g.charge, g.xyz)):
        symbol = _ELEMENTS[int(z) - 1]
        atoms.append(
            dict(
                index=i,
                element=symbol,
                atomic_number=int(z),
                nuclear_charge=float(charge),
                x=float(xyz[0]),
                y=float(xyz[1]),
                z=float(xyz[2]),
            )
        )
        definitions.append(
            dict(
                definition_index=i,
                status="complete",
                shells=[],
                coefficient_convention="normalized primitive",
            )
        )
        assignments.append(dict(atom_index=i, element=symbol, definition_index=i, status="resolved"))
    counts = Counter()
    for shell in g.shells:
        atom, ell = shell.atom, shell.l
        require(shell.first == len(rows), "Unexpected AO sequence.")
        counts[atom, ell] += 1
        label = f"{counts[atom, ell]}{'spdfg'[ell]}"
        for part in _components(ell):
            rows.append(
                dict(row=len(rows), atom_index=atom, symbol=atoms[atom]["element"], label=label + part)
            )
        # GBW stores coefficients on unnormalised primitives. Remove the
        # exponent-dependent factor. The field engine normalises the contraction.
        coefficients = shell.coef / shell.exp ** ((ell + 1.5) / 2)
        primitives = [
            dict(exponent=float(a), coefficients=[float(c)]) for a, c in zip(shell.exp, coefficients)
        ]
        definitions[atom]["shells"].append(
            dict(
                status="complete",
                angular_momenta=[ell],
                primitive_count_expected=len(primitives),
                primitives=primitives,
            )
        )
    require(len(rows) == g.n, "Basis and orbital dimensions differ.")
    return atoms, definitions, assignments, rows


def _densities(reader, path, g, names):
    if not names:
        return {}
    require(g.kind == "gbw", "Density matrices require the parent GBW.")
    menu = reader.summary(path)
    require(menu["nAO"] == g.n, "GBW and density dimensions differ.")
    available = {row["name"]: row for row in density_records(menu)}
    require(all(name in available for name in names), "Unknown scalar AO density.")
    densities = {}
    with reader._session(path, menu["source_version"], matrices=not menu["qd"], rotations=False) as slot:
        previous, arrays = None, None
        for name in names:
            record = available[name]
            if menu["qd"]:
                key = record["multiplicity"], record["root"]
                if previous != key:
                    _, arrays = slot.session.state(*key)
                    previous = key
                matrix = arrays[record["storage_token"]]
            else:
                matrix = slot.session.matrix(name)
            densities[name] = dict(
                record,
                matrix=matrix,
                shape=list(matrix.shape),
                basis="ao",
                status="available",
                native_precision=dict(_PRECISION),
            )
    return densities


def read_wavefunction(reader, path, *, density_names=None, source_name=None):
    """Adapt saved data to the same field source contract as official exports.

    Return the basis with normalized primitive coefficients, coordinates
    in bohr and NumPy coefficient matrices in the original AO order.
    A sequence of ``density_names`` selects exact records from the parent
    GBW's density menu. The first becomes primary. A density-file path
    requires at least one name. ``source_name`` overrides the source label.
    Unsupported orbital kinds and unknown density identifiers raise ValueError.
    """
    if isinstance(density_names, (str, bytes)):
        raise ValueError("Supply a sequence of exact density identifiers.")
    names = list(density_names or ())
    path = Path(path)
    if path.suffix.lower() in {".densities", ".densitiesinfo"}:
        require(names, "Select an exact density name from the density summary.")
        path = path.with_suffix(".gbw")
    with guard([path]):
        g = checked_read(path)
        require(g.kind in FIELD_ORBITALS, "Unsupported field source.")
        atoms, definitions, assignments, rows = _basis(g)
        densities = _densities(reader, path.with_suffix(".densities"), g, names)
        channels, invalid = [], []
        for i, coeff in enumerate(g.C):
            spin = ("alpha", "beta")[i] if len(g.C) == 2 else "restricted"
            upper = 2 if len(g.C) == 1 else 1
            occ = g.raw_vector1[i]
            if g.vector_names[0] != "occupations" or np.any((occ < 0) | (occ > upper)):
                invalid.append(
                    dict(native_operator=i, reason="Raw vector unavailable for reconstructing a density")
                )
            channels.append(
                dict(
                    id=f"native-mo-block-1-channel-{i + 1}",
                    spin=spin,
                    native_operator=i,
                    mo_indices=list(range(g.n)),
                    occupations=occ,
                    ao_rows=rows,
                    coefficients=coeff,
                    shape=list(coeff.shape),
                    status="complete",
                    native_precision=dict(_PRECISION),
                    vector_names=list(g.vector_names),
                )
            )
        data = _saved_records(
            source_name=source_name or path.name,
            molecule={},
            document={},
            atoms=atoms,
            units="bohr",
            origin=None,
            definitions=definitions,
            assignments=assignments,
            n_ao=g.n,
            channels=channels,
            occupation_range_diagnostics=invalid,
            molecular_charge=None,
            multiplicity=None,
            native_hf_type="SAVED",
            label_count=g.n,
            densities=densities,
            density_diagnostics=[],
            binary_profile=g.profile,
        )
        source = data["wavefunction_sources"]["sources"][0]
        selected = names[0] if names else None
        source["native_wavefunction"].update(
            selected_density_name=selected, source_label=selected or path.name
        )
        source["native_export"] = dict(
            utility="orca_parser.binary",
            version=__version__,
            orbital_file=str(path),
            density_name=selected,
            calculation_restarted=False,
        )
        return data
