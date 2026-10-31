"""RDKit-backed molecule graph resolution for Workbench chemistry views."""

from __future__ import annotations

from math import isfinite, sqrt
from typing import Any, Iterable, Mapping

from orca_parser.final_snapshot import get_final_geometry, get_final_mayer_section
from orca_parser.output.job_state import get_charge, get_multiplicity


METAL_SYMBOLS = {
    "Li",
    "Be",
    "Na",
    "Mg",
    "Al",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
}


def resolve_molecule_graph_from_data(
    data: Mapping[str, Any],
    options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve a graph from parsed ORCA data without reparsing raw output text."""

    options = options or {}
    atoms = _atoms_from_final_geometry(data)
    mayer = get_final_mayer_section(dict(data))
    parser_bonds = _first_list(mayer.get("bond_orders"), mayer.get("bonds"))
    return resolve_rdkit_molecule_graph(
        atoms=atoms,
        parser_bonds=parser_bonds,
        charge=get_charge(dict(data)),
        multiplicity=get_multiplicity(dict(data)),
        options=options,
    )


def resolve_rdkit_molecule_graph(
    atoms: Iterable[Mapping[str, Any]],
    parser_bonds: Iterable[Mapping[str, Any]] | None = None,
    *,
    charge: Any = None,
    multiplicity: Any = None,
    options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Infer an RDKit molecule graph from XYZ coordinates and compare parser bonds."""

    options = options or {}
    warnings: list[str] = []
    normalized_atoms = _normalize_atoms(atoms, warnings)
    atom_rows = [atom["row"] for atom in normalized_atoms]
    atom_row_set = set(atom_rows)
    normalized_parser_bonds = _normalize_parser_bonds(parser_bonds or [], atom_row_set, warnings)
    parser_by_pair = {_pair_key(bond["from_row"], bond["to_row"]): bond for bond in normalized_parser_bonds}
    charge_int = _coerce_int(charge)
    multiplicity_int = _coerce_int(multiplicity)

    if not normalized_atoms:
        return _base_payload(
            available=False,
            atom_count=0,
            parser_bonds=normalized_parser_bonds,
            warnings=warnings,
            error="No valid atoms were supplied for molecule graph resolution.",
        )

    _append_risk_warnings(normalized_atoms, charge_int, multiplicity_int, warnings)
    rdkit_result = _rdkit_graph_from_xyz(
        normalized_atoms,
        charge=charge_int,
        options=options,
        warnings=warnings,
    )

    rdkit_bonds = rdkit_result.get("bonds", [])
    rdkit_by_pair = {_pair_key(bond["from_row"], bond["to_row"]): bond for bond in rdkit_bonds}
    comparison = _compare_pair_sets(set(parser_by_pair), set(rdkit_by_pair))
    selected_source = _selected_graph_source(
        parser_count=len(parser_by_pair),
        rdkit_count=len(rdkit_by_pair),
        jaccard=comparison["jaccard"],
        prefer_parser=bool(options.get("prefer_parser", True)),
        rdkit_available=bool(rdkit_result.get("available")),
    )
    if selected_source in {"parser_rdkit_conflict", "rdkit_xyz_with_parser_conflict"}:
        warnings.append(
            "RDKit-inferred connectivity disagrees with parser bond evidence; "
            "exported molecule formats should be inspected before use."
        )

    selected_bonds = _selected_bonds(
        selected_source=selected_source,
        parser_by_pair=parser_by_pair,
        rdkit_by_pair=rdkit_by_pair,
    )
    high_risk = _has_high_risk(normalized_atoms, multiplicity_int)
    export_ready = (
        bool(rdkit_result.get("available"))
        and bool(rdkit_by_pair)
        and (not parser_by_pair or comparison["jaccard"] >= 0.9)
        and not high_risk
        and rdkit_result.get("bond_order_mode") == "bond_order"
    )

    payload = _base_payload(
        available=bool(selected_bonds or rdkit_result.get("available")),
        atom_count=len(normalized_atoms),
        parser_bonds=normalized_parser_bonds,
        warnings=warnings,
        error=rdkit_result.get("error"),
    )
    payload.update(
        {
            "rdkit_available": bool(rdkit_result.get("available")),
            "rdkit_version": rdkit_result.get("version"),
            "selected_source": selected_source,
            "bond_order_mode": rdkit_result.get("bond_order_mode"),
            "charge_used": rdkit_result.get("charge_used"),
            "multiplicity": multiplicity_int,
            "bond_count": len(selected_bonds),
            "rdkit_bond_count": len(rdkit_bonds),
            "parser_bond_count": len(normalized_parser_bonds),
            "bonds": selected_bonds,
            "rdkit_bonds": rdkit_bonds,
            "agreement": comparison,
            "mol_block": rdkit_result.get("mol_block") if options.get("include_mol_block", True) else None,
            "smiles": rdkit_result.get("smiles") if options.get("include_smiles", True) else None,
            "coordinates": rdkit_result.get("coordinates", []),
            "export_ready": export_ready,
            "provenance": (
                "RDKit graph resolution from parsed ORCA Cartesian coordinates; "
                "parser bond-order rows are used only as structured comparison evidence."
            ),
        }
    )
    return payload


def _rdkit_graph_from_xyz(
    atoms: list[dict[str, Any]],
    *,
    charge: int | None,
    options: Mapping[str, Any],
    warnings: list[str],
) -> dict[str, Any]:
    try:
        from rdkit import Chem
        from rdkit.Chem import rdDetermineBonds
        import rdkit
    except Exception as exc:  # noqa: BLE001
        return {
            "available": False,
            "version": None,
            "bonds": [],
            "bond_order_mode": None,
            "charge_used": None,
            "mol_block": None,
            "smiles": None,
            "coordinates": [],
            "error": f"RDKit is not available: {exc}",
        }

    if not all(_has_xyz(atom) for atom in atoms):
        return {
            "available": False,
            "version": getattr(rdkit, "__version__", None),
            "bonds": [],
            "bond_order_mode": None,
            "charge_used": None,
            "mol_block": None,
            "smiles": None,
            "coordinates": [],
            "error": "3D Cartesian coordinates are required for RDKit XYZ graph inference.",
        }

    charge_used = charge if charge is not None else 0
    if charge is None:
        warnings.append("Molecular charge was not parsed; RDKit bond-order assignment assumed charge 0.")

    xyz_block = _xyz_block(atoms)
    mol = Chem.MolFromXYZBlock(xyz_block)
    if mol is None:
        return {
            "available": False,
            "version": getattr(rdkit, "__version__", None),
            "bonds": [],
            "bond_order_mode": None,
            "charge_used": charge_used,
            "mol_block": None,
            "smiles": None,
            "coordinates": [],
            "error": "RDKit could not build a molecule from the parsed XYZ block.",
        }

    use_hueckel = bool(options.get("use_hueckel", False))
    use_vdw = bool(options.get("use_vdw", True))
    cov_factor = _coerce_float(options.get("cov_factor"), default=1.3)
    bond_order_mode = "bond_order"
    try:
        rdDetermineBonds.DetermineBonds(
            mol,
            useHueckel=use_hueckel,
            charge=charge_used,
            covFactor=cov_factor,
            allowChargedFragments=True,
            embedChiral=True,
            useAtomMap=True,
            useVdw=use_vdw,
        )
    except Exception as bond_exc:  # noqa: BLE001
        warnings.append(
            "RDKit bond-order assignment failed; falling back to coordinate-derived connectivity only: "
            f"{bond_exc}"
        )
        mol = Chem.MolFromXYZBlock(xyz_block)
        try:
            rdDetermineBonds.DetermineConnectivity(
                mol,
                useHueckel=use_hueckel,
                charge=charge_used,
                covFactor=cov_factor,
                useVdw=use_vdw,
            )
            mol.UpdatePropertyCache(strict=False)
            bond_order_mode = "connectivity_only"
        except Exception as connectivity_exc:  # noqa: BLE001
            return {
                "available": False,
                "version": getattr(rdkit, "__version__", None),
                "bonds": [],
                "bond_order_mode": None,
                "charge_used": charge_used,
                "mol_block": None,
                "smiles": None,
                "coordinates": [],
                "error": f"RDKit coordinate connectivity failed: {connectivity_exc}",
            }

    for index, atom_row in enumerate(atom["row"] for atom in atoms):
        rd_atom = mol.GetAtomWithIdx(index)
        rd_atom.SetAtomMapNum(int(atom_row))
        rd_atom.SetProp("orca_atom_row", str(atom_row))

    bonds = []
    for bond in mol.GetBonds():
        from_row = atoms[bond.GetBeginAtomIdx()]["row"]
        to_row = atoms[bond.GetEndAtomIdx()]["row"]
        left, right = sorted((from_row, to_row))
        bonds.append(
            {
                "from_row": left,
                "to_row": right,
                "source": "rdkit_xyz",
                "bond_order": float(bond.GetBondTypeAsDouble()),
                "bond_type": str(bond.GetBondType()),
                "is_aromatic": bool(bond.GetIsAromatic()),
                "confidence": 0.75 if bond_order_mode == "bond_order" else 0.6,
            }
        )
    bonds.sort(key=lambda row: (row["from_row"], row["to_row"]))

    mol_block = None
    smiles = None
    coordinates = []
    try:
        from rdkit.Chem import rdDepictor

        layout_mol = Chem.Mol(mol)
        rdDepictor.Compute2DCoords(layout_mol)
        conformer = layout_mol.GetConformer()
        for index, atom in enumerate(atoms):
            position = conformer.GetAtomPosition(index)
            coordinates.append({"atom_row": atom["row"], "x": float(position.x), "y": float(position.y)})
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"RDKit 2D coordinate generation failed: {exc}")

    if options.get("include_mol_block", True):
        try:
            mol_block = Chem.MolToMolBlock(mol)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"RDKit MOL block export failed: {exc}")
    if options.get("include_smiles", True):
        try:
            smiles = Chem.MolToSmiles(mol)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"RDKit SMILES export failed: {exc}")

    return {
        "available": True,
        "version": getattr(rdkit, "__version__", None),
        "bonds": bonds,
        "bond_order_mode": bond_order_mode,
        "charge_used": charge_used,
        "mol_block": mol_block,
        "smiles": smiles,
        "coordinates": coordinates,
        "error": None,
    }


def _selected_graph_source(
    *,
    parser_count: int,
    rdkit_count: int,
    jaccard: float | None,
    prefer_parser: bool,
    rdkit_available: bool,
) -> str:
    if parser_count and rdkit_count:
        if jaccard is not None and jaccard >= 0.9:
            return "parser+rdkit_agree"
        return "parser_rdkit_conflict" if prefer_parser else "rdkit_xyz_with_parser_conflict"
    if rdkit_count:
        return "rdkit_xyz"
    if parser_count:
        return "parser_only" if rdkit_available else "parser_only_rdkit_unavailable"
    return "no_graph"


def _selected_bonds(
    *,
    selected_source: str,
    parser_by_pair: Mapping[tuple[int, int], Mapping[str, Any]],
    rdkit_by_pair: Mapping[tuple[int, int], Mapping[str, Any]],
) -> list[dict[str, Any]]:
    use_parser = selected_source.startswith("parser")
    selected_pairs = parser_by_pair if use_parser else rdkit_by_pair
    bonds = []
    for key in sorted(selected_pairs):
        parser_bond = parser_by_pair.get(key)
        rdkit_bond = rdkit_by_pair.get(key)
        selected = parser_bond if use_parser else rdkit_bond
        if selected is None:
            continue
        agreement = "shared" if parser_bond and rdkit_bond else "parser_only" if parser_bond else "rdkit_only"
        bonds.append(
            {
                "from_row": key[0],
                "to_row": key[1],
                "source": selected_source,
                "bond_order": selected.get("bond_order"),
                "parser_bond_order": parser_bond.get("bond_order") if parser_bond else None,
                "rdkit_bond_order": rdkit_bond.get("bond_order") if rdkit_bond else None,
                "rdkit_bond_type": rdkit_bond.get("bond_type") if rdkit_bond else None,
                "is_aromatic": bool(rdkit_bond.get("is_aromatic")) if rdkit_bond else False,
                "agreement": agreement,
                "confidence": _edge_confidence(agreement, selected_source),
            }
        )
    return bonds


def _edge_confidence(agreement: str, selected_source: str) -> float:
    if agreement == "shared":
        return 0.95
    if agreement == "rdkit_only" and "conflict" not in selected_source:
        return 0.75
    if agreement == "parser_only" and "conflict" not in selected_source:
        return 0.8
    return 0.55


def _compare_pair_sets(parser_pairs: set[tuple[int, int]], rdkit_pairs: set[tuple[int, int]]) -> dict[str, Any]:
    shared = parser_pairs & rdkit_pairs
    parser_only = parser_pairs - rdkit_pairs
    rdkit_only = rdkit_pairs - parser_pairs
    union = parser_pairs | rdkit_pairs
    jaccard = len(shared) / len(union) if union else None
    return {
        "shared": len(shared),
        "parser_only": len(parser_only),
        "rdkit_only": len(rdkit_only),
        "union": len(union),
        "jaccard": jaccard,
        "parser_only_pairs": [_pair_dict(pair) for pair in sorted(parser_only)],
        "rdkit_only_pairs": [_pair_dict(pair) for pair in sorted(rdkit_only)],
    }


def _normalize_atoms(atoms: Iterable[Mapping[str, Any]], warnings: list[str]) -> list[dict[str, Any]]:
    normalized = []
    seen_rows: set[int] = set()
    for index, atom in enumerate(atoms, start=1):
        row = _coerce_int(_first_present(atom, "row", "atom_row", "index", "atom_index")) or index
        if row in seen_rows:
            warnings.append(f"Skipped duplicate atom row {row}.")
            continue
        symbol = _canonical_symbol(_first_present(atom, "symbol", "element", "atom"))
        if not symbol:
            warnings.append(f"Skipped atom row {row} with missing element symbol.")
            continue
        x = _coerce_float(_first_present(atom, "x", "x_ang", "xAng", "x_angstrom"), default=None)
        y = _coerce_float(_first_present(atom, "y", "y_ang", "yAng", "y_angstrom"), default=None)
        z = _coerce_float(_first_present(atom, "z", "z_ang", "zAng", "z_angstrom"), default=None)
        normalized_atom = {"row": row, "symbol": symbol, "x": x, "y": y, "z": z}
        normalized.append(normalized_atom)
        seen_rows.add(row)
    normalized.sort(key=lambda atom: atom["row"])
    return normalized


def _normalize_parser_bonds(
    bonds: Iterable[Mapping[str, Any]],
    atom_rows: set[int],
    warnings: list[str],
) -> list[dict[str, Any]]:
    raw_rows = [bond for bond in bonds if isinstance(bond, Mapping)]
    raw_indices: list[int] = []
    for bond in raw_rows:
        left = _bond_endpoint(bond, "from")
        right = _bond_endpoint(bond, "to")
        if left is not None:
            raw_indices.append(left)
        if right is not None:
            raw_indices.append(right)
    offset = _infer_atom_index_offset(raw_indices, atom_rows)
    normalized = []
    seen: set[tuple[int, int]] = set()
    for bond in raw_rows:
        left = _normalize_bond_endpoint(_bond_endpoint(bond, "from"), offset, atom_rows)
        right = _normalize_bond_endpoint(_bond_endpoint(bond, "to"), offset, atom_rows)
        if left is None or right is None or left == right:
            continue
        key = _pair_key(left, right)
        if key in seen:
            continue
        seen.add(key)
        normalized.append(
            {
                "from_row": key[0],
                "to_row": key[1],
                "source": str(bond.get("source") or "parser"),
                "bond_order": _coerce_float(
                    _first_present(bond, "bond_order", "bondOrder", "mayer_bond_order", "order"),
                    default=None,
                ),
            }
        )
    if raw_rows and not normalized:
        warnings.append("Parser bond rows were present but could not be mapped onto geometry atom rows.")
    normalized.sort(key=lambda row: (row["from_row"], row["to_row"]))
    return normalized


def _bond_endpoint(bond: Mapping[str, Any], side: str) -> int | None:
    if side == "from":
        return _coerce_int(
            _first_present(bond, "from_row", "from", "atom_i", "atom1", "atom_1", "i", "a")
        )
    return _coerce_int(
        _first_present(bond, "to_row", "to", "atom_j", "atom2", "atom_2", "j", "b")
    )


def _infer_atom_index_offset(raw_indices: Iterable[int], atom_rows: set[int]) -> int:
    indices = [index for index in raw_indices if isinstance(index, int)]
    if not indices:
        return 0
    if all(index in atom_rows for index in indices):
        return 0
    if all(index + 1 in atom_rows for index in indices):
        return 1
    return 0


def _normalize_bond_endpoint(value: int | None, offset: int, atom_rows: set[int]) -> int | None:
    if value is None:
        return None
    if offset:
        shifted = value + offset
        if shifted in atom_rows:
            return shifted
    if value in atom_rows:
        return value
    shifted = value + offset
    if shifted in atom_rows:
        return shifted
    return None


def _append_risk_warnings(
    atoms: list[dict[str, Any]],
    charge: int | None,
    multiplicity: int | None,
    warnings: list[str],
) -> None:
    if charge is None:
        warnings.append("Total charge is unavailable; charged or zwitterionic bond orders may be misassigned.")
    if multiplicity is not None and multiplicity > 1:
        warnings.append("Open-shell multiplicity detected; radical/local-spin chemistry needs inspection beyond XYZ inference.")
    if any(atom["symbol"] in METAL_SYMBOLS for atom in atoms):
        warnings.append("Metal atoms detected; RDKit XYZ bond perception may not capture coordination chemistry reliably.")


def _has_high_risk(atoms: list[dict[str, Any]], multiplicity: int | None) -> bool:
    return bool(multiplicity is not None and multiplicity > 1) or any(atom["symbol"] in METAL_SYMBOLS for atom in atoms)


def _atoms_from_final_geometry(data: Mapping[str, Any]) -> list[dict[str, Any]]:
    geometry = get_final_geometry(dict(data))
    rows = _first_list(
        geometry.get("cartesian_angstrom"),
        geometry.get("atoms"),
        geometry.get("coordinates"),
        geometry.get("cartesian"),
    )
    atoms = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            continue
        atoms.append(
            {
                "row": _coerce_int(_first_present(row, "row", "atom_row", "index")) or index,
                "symbol": _first_present(row, "symbol", "element", "atom"),
                "x": _first_present(row, "x_ang", "x", "x_angstrom"),
                "y": _first_present(row, "y_ang", "y", "y_angstrom"),
                "z": _first_present(row, "z_ang", "z", "z_angstrom"),
            }
        )
    return atoms


def _xyz_block(atoms: list[dict[str, Any]]) -> str:
    lines = [str(len(atoms)), "ORCAParser2 parsed geometry for RDKit graph resolution"]
    for atom in atoms:
        lines.append(f"{atom['symbol']} {atom['x']:.10f} {atom['y']:.10f} {atom['z']:.10f}")
    return "\n".join(lines) + "\n"


def _has_xyz(atom: Mapping[str, Any]) -> bool:
    return all(isinstance(atom.get(axis), (int, float)) and isfinite(float(atom[axis])) for axis in ("x", "y", "z"))


def _base_payload(
    *,
    available: bool,
    atom_count: int,
    parser_bonds: list[dict[str, Any]],
    warnings: list[str],
    error: str | None = None,
) -> dict[str, Any]:
    return {
        "available": available,
        "engine": "rdkit",
        "atom_count": atom_count,
        "bond_count": 0,
        "rdkit_available": False,
        "rdkit_version": None,
        "rdkit_bond_count": 0,
        "parser_bond_count": len(parser_bonds),
        "selected_source": "no_graph",
        "bond_order_mode": None,
        "charge_used": None,
        "multiplicity": None,
        "bonds": [],
        "rdkit_bonds": [],
        "agreement": _compare_pair_sets(set(), set()),
        "mol_block": None,
        "smiles": None,
        "coordinates": [],
        "export_ready": False,
        "warnings": warnings,
        "provenance": "RDKit graph resolution from parsed ORCA Cartesian coordinates.",
        "error": error,
    }


def _pair_key(left: int, right: int) -> tuple[int, int]:
    return tuple(sorted((int(left), int(right))))  # type: ignore[return-value]


def _pair_dict(pair: tuple[int, int]) -> dict[str, int]:
    return {"from_row": pair[0], "to_row": pair[1]}


def _first_list(*values: Any) -> list[Any]:
    for value in values:
        if isinstance(value, list):
            return value
        if isinstance(value, Mapping) and isinstance(value.get("rows"), list):
            return value["rows"]
    return []


def _first_present(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _canonical_symbol(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    letters = "".join(char for char in text if char.isalpha())
    if not letters:
        return ""
    return letters[0].upper() + letters[1:].lower()


def _coerce_int(value: Any) -> int | None:
    try:
        if value is None or value == "":
            return None
        number = float(value)
        if number.is_integer():
            return int(number)
    except (TypeError, ValueError):
        return None
    return None


def _coerce_float(value: Any, *, default: float | None) -> float | None:
    try:
        if value is None or value == "":
            return default
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if isfinite(number) else default


def distance_between_rows(left: Mapping[str, Any], right: Mapping[str, Any]) -> float | None:
    """Return the Cartesian distance between two normalized atoms, if possible."""

    if not (_has_xyz(left) and _has_xyz(right)):
        return None
    return sqrt(
        (float(left["x"]) - float(right["x"])) ** 2
        + (float(left["y"]) - float(right["y"])) ** 2
        + (float(left["z"]) - float(right["z"])) ** 2
    )
