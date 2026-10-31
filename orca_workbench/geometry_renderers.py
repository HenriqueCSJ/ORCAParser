"""Optional geometry renderers for ORCA Workbench.

The interactive Workbench molecule view is deliberately browser-native and
always available. This module hosts optional publication-quality renderers that
consume parsed ORCAParser data and return render artifacts without changing the
parser/UI boundary.
"""

from __future__ import annotations

from importlib import metadata
from pathlib import Path
import tempfile
from typing import Any, Mapping


BOHR_TO_ANGSTROM = 0.529177210903

XYZRENDER_PRESETS = [
    "default",
    "flat",
    "paton",
    "pmol",
    "skeletal",
    "bubble",
    "vdw",
    "tube",
    "btube",
    "mtube",
    "wire",
    "graph",
]


def geometry_renderer_status() -> dict[str, Any]:
    """Return optional geometry-renderer availability."""

    try:
        version = metadata.version("xyzrender")
    except metadata.PackageNotFoundError:
        return {
            "renderers": [
                {
                    "id": "xyzrender",
                    "available": False,
                    "version": None,
                    "presets": XYZRENDER_PRESETS,
                    "install_hint": 'python -m pip install -e ".[workbench-xyzrender]"',
                }
            ]
        }
    return {
        "renderers": [
            {
                "id": "xyzrender",
                "available": True,
                "version": version,
                "presets": XYZRENDER_PRESETS,
                "install_hint": "",
            }
        ]
    }


def render_geometry_publication(data: Mapping[str, Any], options: Mapping[str, Any]) -> dict[str, Any]:
    """Render parser geometry with optional publication renderer support."""

    renderer = str(options.get("renderer") or "xyzrender")
    if renderer != "xyzrender":
        return _unavailable_payload(renderer, f"Unknown geometry renderer: {renderer}")
    try:
        import xyzrender  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        return _unavailable_payload(
            renderer,
            f"xyzrender is not installed or failed to import: {exc}",
        )

    atoms = _geometry_atoms_from_parser_data(data)
    if not atoms:
        raise ValueError("No Cartesian geometry was available in parsed parser data.")

    preset = str(options.get("preset") or "default")
    if preset not in XYZRENDER_PRESETS:
        preset = "default"
    hydrogen_mode = str(options.get("hydrogen_mode") or "auto")
    bond_orders = bool(options.get("bond_orders", True))
    interactions = bool(options.get("interactions", True))
    show_indices = bool(options.get("show_indices", False))
    transparent = bool(options.get("transparent", True))
    warnings: list[str] = []

    with tempfile.TemporaryDirectory(prefix="orca-workbench-xyzrender-") as tmp:
        xyz_path = Path(tmp) / "parser-geometry.xyz"
        _write_xyz(xyz_path, atoms, title="ORCAParser2 parsed geometry")
        try:
            mol = xyzrender.load(
                xyz_path,
                rebuild=True,
                quick=not bond_orders,
                nci_detect=interactions,
            )
        except Exception as exc:  # noqa: BLE001
            if interactions:
                warnings.append(f"NCI/intermolecular detection failed and was disabled: {exc}")
                mol = xyzrender.load(
                    xyz_path,
                    rebuild=True,
                    quick=not bond_orders,
                    nci_detect=False,
                )
            else:
                raise
        render_kwargs = {
            "config": preset,
            "bo": bond_orders,
            "idx": "sn" if show_indices else False,
            "transparent": transparent,
            "bond_color_by_element": True,
            "bond_gradient": True,
        }
        if hydrogen_mode == "all":
            render_kwargs["hy"] = True
        elif hydrogen_mode == "none":
            render_kwargs["no_hy"] = True
        svg = str(xyzrender.render(mol, **render_kwargs))

    return {
        "available": True,
        "renderer": "xyzrender",
        "version": getattr(xyzrender, "__version__", None),
        "svg": svg,
        "atom_count": len(atoms),
        "preset": preset,
        "bond_orders": bond_orders,
        "interactions": interactions,
        "hydrogen_mode": hydrogen_mode,
        "warnings": warnings,
        "provenance": (
            "Rendered by xyzrender from ORCAParser2 parsed Cartesian coordinates. "
            "Bond orders and intermolecular/NCI interactions are renderer-derived "
            "display features and can be disabled independently."
        ),
    }


def _unavailable_payload(renderer: str, error: str) -> dict[str, Any]:
    return {
        "available": False,
        "renderer": renderer,
        "version": None,
        "svg": "",
        "atom_count": 0,
        "preset": "",
        "bond_orders": False,
        "interactions": False,
        "hydrogen_mode": "auto",
        "warnings": [],
        "provenance": "",
        "error": error,
        "install_hint": 'python -m pip install -e ".[workbench-xyzrender]"',
    }


def _geometry_atoms_from_parser_data(data: Mapping[str, Any]) -> list[dict[str, float | str]]:
    final_snapshot = _record(data.get("final_snapshot"))
    final_geometry = _record(final_snapshot.get("geometry"))
    geometry = final_geometry or _record(data.get("geometry"))
    rows = _rows(geometry.get("cartesian_angstrom"))
    if rows:
        return _atoms_from_rows(rows, "ang")
    rows = _rows(geometry.get("cartesian_au"))
    return _atoms_from_rows(rows, "au")


def _atoms_from_rows(rows: list[Mapping[str, Any]], unit: str) -> list[dict[str, float | str]]:
    atoms: list[dict[str, float | str]] = []
    for row in rows:
        atom = _atom_from_row(row, unit)
        if atom:
            atoms.append(atom)
    return atoms


def _atom_from_row(row: Mapping[str, Any], unit: str) -> dict[str, float | str] | None:
    symbol = str(row.get("symbol") or row.get("element") or row.get("atom") or "").strip()
    if not symbol:
        return None
    if unit == "au":
        x = _number(row.get("x_au"), row.get("x"))
        y = _number(row.get("y_au"), row.get("y"))
        z = _number(row.get("z_au"), row.get("z"))
        factor = BOHR_TO_ANGSTROM
    else:
        x = _number(row.get("x_ang"), row.get("x_angstrom"), row.get("x"))
        y = _number(row.get("y_ang"), row.get("y_angstrom"), row.get("y"))
        z = _number(row.get("z_ang"), row.get("z_angstrom"), row.get("z"))
        factor = 1.0
    if x is None or y is None or z is None:
        return None
    return {
        "symbol": symbol,
        "x": x * factor,
        "y": y * factor,
        "z": z * factor,
    }


def _write_xyz(path: Path, atoms: list[dict[str, float | str]], *, title: str) -> None:
    lines = [f"{len(atoms)}\n", f"{title}\n"]
    for atom in atoms:
        lines.append(
            f"{atom['symbol']:<3} {float(atom['x']):15.8f} {float(atom['y']):15.8f} {float(atom['z']):15.8f}\n"
        )
    path.write_text("".join(lines), encoding="utf-8")


def _record(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _rows(value: Any) -> list[Mapping[str, Any]]:
    return [row for row in value if isinstance(row, Mapping)] if isinstance(value, list) else []


def _number(*values: Any) -> float | None:
    for value in values:
        if isinstance(value, bool) or value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None
