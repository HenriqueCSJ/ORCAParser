"""Optional RDKit depiction helpers for Workbench presentation layers."""

from __future__ import annotations

from typing import Any, Iterable, Mapping


def build_rdkit_2d_layout(
    atoms: Iterable[Mapping[str, Any]],
    bonds: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Return RDKit 2D coordinates for already parsed atom/bond connectivity."""

    try:
        from rdkit import Chem
        from rdkit.Chem import rdDepictor
        import rdkit
    except Exception as exc:  # noqa: BLE001
        return _unavailable_payload(f"RDKit is not available: {exc}")

    warnings: list[str] = []
    periodic_table = Chem.GetPeriodicTable()
    row_to_index: dict[int, int] = {}
    index_to_row: list[int] = []
    molecule = Chem.RWMol()

    for raw_atom in atoms:
        row = _coerce_int(raw_atom.get("row"))
        symbol = _canonical_element_symbol(raw_atom.get("symbol"), periodic_table)
        if row is None:
            warnings.append("Skipped atom with missing row index.")
            continue
        if row in row_to_index:
            warnings.append(f"Skipped duplicate atom row {row}.")
            continue
        if not symbol:
            warnings.append(f"Skipped atom row {row} with unsupported element symbol.")
            continue
        atom = Chem.Atom(symbol)
        atom.SetNoImplicit(True)
        row_to_index[row] = molecule.AddAtom(atom)
        index_to_row.append(row)

    if not row_to_index:
        return {
            "available": False,
            "engine": "rdkit",
            "version": getattr(rdkit, "__version__", None),
            "atom_count": 0,
            "bond_count": 0,
            "coordinates": [],
            "warnings": warnings,
            "provenance": "No valid atoms were supplied for RDKit 2D depiction.",
            "error": "No valid atoms were supplied.",
        }

    seen_bonds: set[tuple[int, int]] = set()
    for raw_bond in bonds:
        from_row = _coerce_int(raw_bond.get("from_row"))
        to_row = _coerce_int(raw_bond.get("to_row"))
        if from_row is None or to_row is None or from_row == to_row:
            continue
        if from_row not in row_to_index or to_row not in row_to_index:
            continue
        key = tuple(sorted((from_row, to_row)))
        if key in seen_bonds:
            continue
        seen_bonds.add(key)
        molecule.AddBond(row_to_index[from_row], row_to_index[to_row], Chem.BondType.SINGLE)

    mol = molecule.GetMol()
    try:
        mol.UpdatePropertyCache(strict=False)
        rdDepictor.Compute2DCoords(mol)
        conformer = mol.GetConformer()
    except Exception as exc:  # noqa: BLE001
        return {
            "available": False,
            "engine": "rdkit",
            "version": getattr(rdkit, "__version__", None),
            "atom_count": len(row_to_index),
            "bond_count": len(seen_bonds),
            "coordinates": [],
            "warnings": warnings,
            "provenance": "RDKit 2D depiction failed for the supplied presentation connectivity.",
            "error": str(exc),
        }

    coordinates = []
    for mol_index, atom_row in enumerate(index_to_row):
        position = conformer.GetAtomPosition(mol_index)
        coordinates.append(
            {
                "atom_row": atom_row,
                "x": float(position.x),
                "y": float(position.y),
            }
        )

    return {
        "available": True,
        "engine": "rdkit",
        "version": getattr(rdkit, "__version__", None),
        "atom_count": len(row_to_index),
        "bond_count": len(seen_bonds),
        "coordinates": coordinates,
        "warnings": warnings,
        "provenance": (
            "RDKit Compute2DCoords depiction from Workbench presentation atoms "
            "and connectivity; ORCA text extraction remains parser-owned."
        ),
    }


def _unavailable_payload(error: str) -> dict[str, Any]:
    return {
        "available": False,
        "engine": "rdkit",
        "version": None,
        "atom_count": 0,
        "bond_count": 0,
        "coordinates": [],
        "warnings": [],
        "provenance": "RDKit 2D depiction is optional and unavailable in this environment.",
        "error": error,
    }


def _coerce_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _canonical_element_symbol(value: Any, periodic_table: Any) -> str | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    candidates = [raw, raw[:1].upper() + raw[1:].lower()]
    for candidate in candidates:
        try:
            if periodic_table.GetAtomicNumber(candidate) > 0:
                return candidate
        except RuntimeError:
            continue
    return None
