"""Normalize saved orbital and density records for the shared field engine.

Supported binaries use the Parser reader directly. Explicit ORCA JSON,
MessagePack exports and density-list transcripts have separate decoders.
The field engine checks overlap and density physics before numerical
evaluation. A saved orbital set and a selected correlated density retain
independent identities.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import re
from typing import Any

from .cube import BOHR_ANGSTROM

__all__ = ["NativeWavefunctionError", "parse_native_wavefunction", "read_native_wavefunction",
           "parse_density_list", "classify_density_name", "bind_native_output_context"]


class NativeWavefunctionError(ValueError):
    """Native export is incomplete, unsupported or scientifically ambiguous."""


_REFERENCE_CHANNELS = {"RHF": 1, "RKS": 1, "ROHF": 1, "ROKS": 1, "CASSCF": 1, "UHF": 2, "UKS": 2}
_COORDINATE_FACTORS_TO_BOHR = {
    "Angs": 1 / BOHR_ANGSTROM,
    "Angstrom": 1 / BOHR_ANGSTROM,
    "Angstroms": 1 / BOHR_ANGSTROM,
    "Bohr": 1.0,
    "Bohrs": 1.0,
    "bohr": 1.0,
    "a.u.": 1.0,
    "AU": 1.0,
}
_AO_LABEL = re.compile(r"^\s*(\d+)\s*([A-Z][a-z]?)\s+(\d+[spdfghiklmno][A-Za-z0-9+_()\-]*)\s*$")
_STATE_DENSITY = re.compile(r"^Tdens-(CAS(?:-DPDICPT2)?)\.mult\.(\d+)\.(root|iroot)\.(\d+)\.([pr])$")
_SOC_DENSITY = re.compile(r"^Tdens-(CASQDSOC|CASPTQDSOC|CAS-DPDICPT2QDSOC)\.root\.(\d+)\.p$")
_NATIVE_PRECISION = {"representation": "float64", "source": "official_orca_2json_export",
                     "printed_rounding": False}
_ELEMENTS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
             "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
             "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
             "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og").split()


def _real(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise NativeWavefunctionError(f"{label} requires finite real numeric values; complex/spinor, missing and nonfinite data are unsupported.")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise NativeWavefunctionError(f"{label} exceeds finite float64 representation.") from exc
    if not math.isfinite(result):
        raise NativeWavefunctionError(f"{label} requires finite real numeric values.")
    return result


def _reject_complex_fields(value: Mapping) -> None:
    if any(re.search(r"complex|imag|spinor|kramers", str(key), re.I) and item is not False and item is not None
           for key, item in value.items()):
        raise NativeWavefunctionError("Native complex/spinor representation is unsupported; imaginary components are not discarded.")


def _integer(value: Any, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise NativeWavefunctionError(f"{label} requires an integer >= {minimum}.")
    return value


def _list(value: Any, label: str, length: int | None = None) -> list:
    if not isinstance(value, list) or (length is not None and len(value) != length):
        raise NativeWavefunctionError(f"{label} has an unsupported or inconsistent array shape.")
    return value


def _mapping(value: Any, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise NativeWavefunctionError(f"{label} must be an object.")
    return value


def _unique_object(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if not isinstance(key, str) or key in result:
            raise NativeWavefunctionError("Native export contains duplicate or non-text object keys.")
        result[key] = value
    return result


def _decode(payload: Any) -> Mapping:
    if isinstance(payload, Mapping):
        return payload
    if isinstance(payload, str) or isinstance(payload, bytes) and payload.lstrip().startswith(b"{"):
        try:
            return _mapping(json.loads(payload, object_pairs_hook=_unique_object,
                                      parse_constant=lambda value: (_ for _ in ()).throw(NativeWavefunctionError(f"Nonfinite JSON value {value}."))), "Native export")
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise NativeWavefunctionError("Invalid ORCA JSON export.") from exc
    if isinstance(payload, bytes):
        try:
            import msgpack
        except ImportError as exc:
            raise NativeWavefunctionError("Reading ORCA MessagePack exports requires the optional msgpack dependency.") from exc
        try:
            return _mapping(msgpack.unpackb(payload, raw=False, strict_map_key=True,
                                            object_pairs_hook=_unique_object), "Native export")
        except (ValueError, TypeError, msgpack.ExtraData, msgpack.FormatError, msgpack.StackError) as exc:
            raise NativeWavefunctionError(f"Invalid ORCA MessagePack export: {exc}") from exc
    raise NativeWavefunctionError("Expected an ORCA export object, JSON text, or JSON/MessagePack bytes.")


def classify_density_name(name: str) -> dict | None:
    """Return an exact scalar density identity, or None for an unknown label.

    Keep ``root`` and ``iroot`` distinct. The storage names ``scfp`` and ``scfr``
    alone do not identify a method or state. MO intermediates do not qualify
    as AO densities.
    """
    if not isinstance(name, str) or not name or name != name.strip():
        return None
    generic = re.fullmatch(r"(?:.+\.)?(scfp|scfr)", name)
    if generic:
        return {"name": name, "kind": "electron-density" if generic[1] == "scfp" else "spin-density",
                "storage_token": generic[1], "method_token": None, "scope": "saved_default",
                "root": None, "multiplicity": None, "root_token": None, "state_kind": "unspecified"}
    state = _STATE_DENSITY.fullmatch(name)
    if state and int(state[2]) > 0:
        return {"name": name, "kind": "electron-density" if state[5] == "p" else "spin-density",
                "storage_token": state[5], "method_token": state[1], "scope": "state_specific",
                "root": int(state[4]), "multiplicity": int(state[2]), "root_token": state[3], "state_kind": "spin_free"}
    soc = _SOC_DENSITY.fullmatch(name)
    if soc:
        return {"name": name, "kind": "electron-density", "storage_token": "p", "method_token": soc[1],
                "scope": "state_specific", "root": int(soc[2]), "multiplicity": None,
                "root_token": "root", "state_kind": "spin_orbit"}
    return None


def parse_density_list(transcript: str) -> list[dict]:
    """Read classified density names from the named table in an orca_plot log.

    The external utility route uses this list for discovery only. Repeated
    identical tables are allowed. Conflicting indices or names raise
    NativeWavefunctionError. Original storage names, including distinct
    ``root`` and ``iroot`` labels, remain intact.
    """
    if not isinstance(transcript, str):
        raise NativeWavefunctionError("The density-list transcript must be text.")
    by_index: dict[int, str] = {}
    by_name: dict[str, int] = {}
    result = []
    in_table = False
    for line_number, line in enumerate(transcript.splitlines(), 1):
        if re.fullmatch(r"\s*Index:\s+Name of Density\s*", line):
            in_table = True
            continue
        if not in_table:
            continue
        match = re.fullmatch(r"\s*(\d+):\s+(\S+)\s*", line)
        if not match:
            if line.strip() and not re.fullmatch(r"-+", line.strip()):
                in_table = False
            continue
        index, name = int(match[1]), match[2]
        if index in by_index and by_index[index] != name or name in by_name and by_name[name] != index:
            raise NativeWavefunctionError("The density-list transcript contains conflicting indices or names.")
        if name in by_name:
            continue
        by_index[index], by_name[name] = name, index
        identity = classify_density_name(name)
        if identity is not None:
            result.append({"index": index, **identity, "source_line": line_number,
                           "availability": "listed_not_extracted", "basis": "ao"})
    return result


def _natural_source(source_name: str) -> dict | None:
    label = source_name.replace("\\", "/").rsplit("/", 1)[-1]
    label = re.sub(r"\.(?:json|msgpack|msgpck)$", "", label, flags=re.I)
    if not label.lower().endswith(".natorbs"):
        return None
    state = re.search(r"\.mult\.(\d+)\.(root|iroot)\.(\d+)\.(.+)\.natorbs$", label)
    return {"orbital_file_label": label, "kind": "natural_spatial_orbitals", "identification": "explicit_natorbs_filename",
            "method_token": state[4] if state else None, "multiplicity": int(state[1]) if state else None,
            "root_token": state[2] if state else None, "root": int(state[3]) if state else None,
            "scope": "state_specific" if state else "unspecified", "density_from_occupations": False,
            "density_from_occupations_candidate": True,
            "spin_density_from_occupations": False}


def _components(angular):
    return [""] if angular == 0 else ["z", "x", "y"] if angular == 1 else ["z2", "xz", "yz", "x2y2", "xy"] if angular == 2 else ["0"] + [f"{sign}{m}" for m in range(1, angular + 1) for sign in ("+", "-")]


def parse_native_wavefunction(payload: Any, *, source_name: str, density_names: Sequence[str] | None = None) -> dict:
    """Convert an official ORCA export into Parser field source records.

    ``source_name`` identifies the original orbital file. ``density_names``
    restricts extraction to exact record names. Unsupported individual
    densities remain diagnostics. Orbital coefficients, phases and
    density matrices retain their values without repair. Invalid or
    ambiguous source data raise NativeWavefunctionError.
    """
    if not isinstance(source_name, str) or not source_name.strip():
        raise NativeWavefunctionError("A nonempty native source name is required.")
    document = _decode(payload)
    molecule = _mapping(document.get("Molecule"), "Molecule")
    native_hf_type = molecule.get("HFTyp")
    if native_hf_type not in _REFERENCE_CHANNELS:
        raise NativeWavefunctionError(f"Unsupported native HFTyp {native_hf_type!r}; complex/spinor references are not reinterpreted as real orbitals.")
    n_channels = _REFERENCE_CHANNELS[native_hf_type]
    _reject_complex_fields(molecule)
    molecular_charge = _real(molecule.get("Charge"), "Native molecular charge")
    multiplicity = _integer(molecule.get("Multiplicity"), "Native multiplicity", 1)
    units = molecule.get("CoordinateUnits")
    unit_factor = _COORDINATE_FACTORS_TO_BOHR.get(units) if isinstance(units, str) else None
    if unit_factor is None:
        raise NativeWavefunctionError(f"Unsupported native coordinate units {units!r}.")
    native_atoms = _list(molecule.get("Atoms"), "Atoms")
    if not native_atoms:
        raise NativeWavefunctionError("Native atom coordinates and orbital basis are missing.")
    atoms, definitions, assignments, expected_rows = [], [], [], []
    for atom_index, raw_atom in enumerate(native_atoms):
        atom = _mapping(raw_atom, f"Atom {atom_index}")
        if _integer(atom.get("Idx"), "Native atom index") != atom_index:
            raise NativeWavefunctionError("Native atoms must retain complete zero-based ORCA order.")
        element = atom.get("ElementLabel")
        if not isinstance(element, str) or re.fullmatch(r"[A-Z][a-z]?", element) is None:
            raise NativeWavefunctionError("Native atom element label is unavailable or unsupported.")
        atomic_number = _integer(atom.get("ElementNumber"), "Native atomic number")
        charge = _real(atom.get("NuclearCharge"), "Native nuclear charge")
        if not 1 <= atomic_number <= 118 or not 0 <= charge <= atomic_number or _ELEMENTS[atomic_number - 1] != element:
            raise NativeWavefunctionError("Native atomic number/effective nuclear charge is invalid.")
        xyz = [_real(_real(value, "Native coordinates") * unit_factor, "Converted coordinates") for value in _list(atom.get("Coords"), "Atom coordinates", 3)]
        atoms.append({"index": atom_index, "element": element, "atomic_number": atomic_number,
                      "nuclear_charge": charge, "ZA": charge, **dict(zip(("x", "y", "z"), xyz)),
                      "native_coordinates": list(atom["Coords"]), "source_line": None, "native_precision": dict(_NATIVE_PRECISION)})
        native_shells = _list(atom.get("Basis"), f"Atom {atom_index} orbital Basis")
        if not native_shells:
            raise NativeWavefunctionError("Every atom requires its native orbital basis; auxiliary basis data are not substituted.")
        shells, counts = [], {}
        for shell_index, raw_shell in enumerate(native_shells):
            shell = _mapping(raw_shell, "Native basis shell")
            letter = shell.get("Shell")
            if not isinstance(letter, str) or letter.lower() not in tuple("spdfghiklmno"):
                raise NativeWavefunctionError("Only explicitly identified real spherical native shells are supported.")
            letter = letter.lower()
            angular = "spdfghiklmno".index(letter)
            exponents = [_real(value, "Native Gaussian exponent") for value in _list(shell.get("Exponents"), "Shell exponents")]
            coefficients = [_real(value, "Native contraction coefficient") for value in _list(shell.get("Coefficients"), "Shell coefficients", len(exponents))]
            if not exponents or any(value <= 0 for value in exponents) or not any(coefficients):
                raise NativeWavefunctionError("Native shells require positive exponents and a nonzero contraction.")
            primitives = [{"index": index + 1, "exponent": exponent, "coefficients": [coefficient],
                           "native_precision": dict(_NATIVE_PRECISION)} for index, (exponent, coefficient) in enumerate(zip(exponents, coefficients))]
            shells.append({"shell_index": shell_index, "label": letter.upper(), "angular_momenta": [angular],
                           "primitive_count_expected": len(primitives), "primitive_count_parsed": len(primitives),
                           "primitives": primitives, "coefficient_columns": 1, "status": "complete", "diagnostics": []})
            counts[angular] = counts.get(angular, 0) + 1
            components = _components(angular)
            expected_rows.extend((atom_index, element, f"{counts[angular]}{letter}{component}") for component in components)
        definitions.append({"definition_index": atom_index, "selector": {"kind": "atom", "atom_index": atom_index, "element": element},
                            "shells": shells, "coefficient_convention": "unmodified official ORCA native export coefficients",
                            "status": "complete", "diagnostics": []})
        assignments.append({"atom_index": atom_index, "element": element, "definition_index": atom_index, "status": "resolved"})
    n_ao = len(expected_rows)
    orbitals = _mapping(molecule.get("MolecularOrbitals"), "MolecularOrbitals")
    _reject_complex_fields(orbitals)
    if orbitals.get("EnergyUnit") != "Eh":
        raise NativeWavefunctionError("Native orbital energies must explicitly use Eh.")
    mos = _list(orbitals.get("MOs"), "Native MOs", n_ao * n_channels)
    labels = _list(orbitals.get("OrbitalLabels"), "Native AO labels")
    if len(labels) not in {n_ao, n_ao * n_channels}:
        raise NativeWavefunctionError("Native AO label count does not match the basis/operator dimensions.")
    ao_rows = []
    for index, label in enumerate(labels):
        match = _AO_LABEL.fullmatch(label) if isinstance(label, str) else None
        if match is None or (int(match[1]), match[2], match[3]) != expected_rows[index % n_ao]:
            raise NativeWavefunctionError("Native AO labels/order do not match the explicitly exported spherical basis.")
        if index < n_ao:
            ao_rows.append({"row": index, "atom_index": int(match[1]), "symbol": match[2], "label": match[3],
                            "printed_label": label, "native_label": label, "occurrence": 0, "source_line": None})
    block_id = "native-mo-block-1"
    channels, occupation_range_diagnostics = [], []
    for operator in range(n_channels):
        selected = [_mapping(item, "Native MO") for item in mos[operator * n_ao:(operator + 1) * n_ao]]
        for item in selected:
            _reject_complex_fields(item)
        columns = [[_real(value, "Native MO coefficient") for value in _list(item.get("MOCoefficients"), "MO coefficients", n_ao)] for item in selected]
        occupations = [_real(item.get("Occupancy"), "Native orbital occupancy") for item in selected]
        upper = 1 if n_channels == 2 else 2
        invalid_occupations = [{"mo_index": index, "occupation": value}
                               for index, value in enumerate(occupations) if not 0 <= value <= upper]
        if invalid_occupations:
            occupation_range_diagnostics.append({"native_operator": operator, "allowed_range": [0, upper],
                                                 "invalid_occupations": invalid_occupations})
        energies = [_real(item.get("OrbitalEnergy"), "Native orbital energy") for item in selected]
        channels.append({"id": f"{block_id}-channel-{operator + 1}", "spin": ("alpha", "beta")[operator] if n_channels == 2 else "restricted",
                         "native_operator": operator, "mo_indices": list(range(n_ao)), "occupations": occupations,
                         "energies_Eh": energies, "ao_rows": ao_rows, "coefficients": [list(row) for row in zip(*columns)],
                         "shape": [n_ao, n_ao], "status": "complete", "diagnostics": [], "missing_coefficient_count": 0,
                         "native_precision": dict(_NATIVE_PRECISION),
                         "native_orbital_metadata": [{key: value for key, value in item.items() if key != "MOCoefficients"} for item in selected]})
    selected_names = None
    if density_names is not None:
        if isinstance(density_names, (str, bytes)) or not isinstance(density_names, Sequence) or any(not isinstance(name, str) for name in density_names):
            raise NativeWavefunctionError("density_names must be a sequence of exact native names.")
        selected_names = set(density_names)
    native_densities = _mapping(molecule.get("Densities", {}), "Native Densities")
    densities, density_diagnostics = {}, []
    for name, value in native_densities.items():
        if selected_names is not None and name not in selected_names:
            continue
        identity = classify_density_name(name)
        if identity is None:
            density_diagnostics.append({"name": name, "status": "unsupported", "reason": "Unknown scalar identity or MO-basis intermediate; not declared an AO density."})
            continue
        try:
            matrix = [[_real(item, f"Density {name}") for item in _list(row, f"Density {name} row", n_ao)]
                      for row in _list(value, f"Density {name}", n_ao)]
        except NativeWavefunctionError as exc:
            density_diagnostics.append({"name": name, "status": "unsupported", "reason": str(exc)})
            continue
        densities[name] = {**identity, "basis": "ao", "shape": [n_ao, n_ao], "matrix": matrix,
                           "status": "available", "native_precision": dict(_NATIVE_PRECISION)}
    if selected_names is not None:
        density_diagnostics.extend({"name": name, "status": "missing", "reason": "Requested exact density name is not present in this export."}
                                   for name in sorted(selected_names - native_densities.keys()))
    origin = ([_real(value, "Native origin") for value in _list(molecule["Origin"], "Native origin", 3)]
              if "Origin" in molecule else None)
    return _saved_records(source_name=source_name, molecule=molecule, document=document, atoms=atoms,
                          units=units, origin=origin, definitions=definitions, assignments=assignments,
                          n_ao=n_ao, channels=channels, occupation_range_diagnostics=occupation_range_diagnostics,
                          molecular_charge=molecular_charge, multiplicity=multiplicity, native_hf_type=native_hf_type,
                          label_count=len(labels), densities=densities, density_diagnostics=density_diagnostics)


def _saved_records(*, source_name, molecule, document, atoms, units, origin, definitions,
                   assignments, n_ao, channels, occupation_range_diagnostics, molecular_charge,
                   multiplicity, native_hf_type, label_count, densities, density_diagnostics,
                   binary_profile=None):
    """Assemble one field-engine contract for typed binary and official export sources."""
    n_channels = len(channels)
    block_id = "native-mo-block-1"
    binary = binary_profile is not None
    precision = {"representation": "float64", "source": "orca_binary", "printed_rounding": False} if binary else _NATIVE_PRECISION
    geometry = {"status": "available", "units": "bohr", "atoms": atoms, "source_start_line": None,
                "association": "coordinates exported with this saved orbital basis", "native_coordinate_units": units}
    basis = {"block_index": 0, "definitions": definitions, "atom_definitions": assignments, "geometry": geometry,
             "counts": {"spherical_ao_count": n_ao}, "status": "complete", "diagnostics": [], "source_start_line": None}
    # ORCA's export does not specify whether NuclearCharge includes an ECP/core
    # reduction. It is an independent arithmetic check, not a validated electron
    # count. In particular, a saved natorbs occupation vector can be incomplete
    # even when its coefficient matrix remains usable for orbital amplitudes.
    occupation_sum = math.fsum(value for channel in channels for value in channel["occupations"])
    nuclear_charge_sum = math.fsum(atom["nuclear_charge"] for atom in atoms)
    nuclear_electron_candidate = nuclear_charge_sum - molecular_charge if molecular_charge is not None else None
    count_evidence = {"status": "unavailable", "expected_electrons": None, "source": None,
                      "nuclear_charge_sum": nuclear_charge_sum, "molecular_charge": molecular_charge,
                      "nuclear_charge_minus_molecular_charge": nuclear_electron_candidate,
                      "nuclear_charge_convention": "not_established_for_ecp_or_ghost_atoms",
                      "reason": "The native export does not establish an ECP/core electron convention; an independent electron count is required."}
    occupation_validation = {
        "status": "invalid_occupations" if occupation_range_diagnostics else "independent_electron_count_required",
        "occupation_sum": occupation_sum, "physical_range_valid": not occupation_range_diagnostics,
        "range_diagnostics": occupation_range_diagnostics, "expected_electrons": None, "electron_count_matches": None,
        "difference_from_unverified_nuclear_charge_count": occupation_sum - nuclear_electron_candidate if nuclear_electron_candidate is not None else None,
        "orbital_amplitudes_available": True,
        "reason": ("Saved occupations exceed the native operator's physical range; orbital coefficients are retained."
                   if occupation_range_diagnostics else
                   "Saved occupations require an independently validated electron count and orbital normalization before density reconstruction.")}
    natural = _natural_source(source_name)
    if natural is not None:
        natural["occupation_density_validation"] = occupation_validation
    native = {"schema_version": 1, "status": "native_data_consistent", "source_name": source_name,
              "base_name": molecule.get("BaseName"), "orca_header": dict(_mapping(document.get("ORCA Header", {}), "ORCA Header")),
              "native_hf_type": native_hf_type, "coordinate_units": units, "origin": origin,
              "origin_explicit": "Origin" in molecule, "selected_density_name": None,
              "native_orbital_metadata": {"energy_units": "Eh", "operator_count": n_channels, "orbitals_per_operator": n_ao,
                                          "label_count": label_count, "charge": molecular_charge,
                                          "multiplicity": multiplicity, "point_group": molecule.get("PointGroup")},
              "densities": densities, "density_diagnostics": density_diagnostics,
              "natural_orbital_source": natural, "native_precision": dict(precision),
              "electron_count_evidence": count_evidence, "occupation_density_validation": occupation_validation}
    if binary:
        native["binary_profile"] = binary_profile
    source_identity = {"format": "orca_binary" if binary else "official_orca_2json", "source_name": source_name, "line_start": None, "line_end": None}
    block = {"id": block_id, "header": "Saved ORCA orbitals", "reference_type": "SAVED", "resolved_reference_type": "SAVED",
             "reported_reference_type": "SAVED", "native_reference_type": native_hf_type, "spin_layout": "saved_orbitals",
             "source": source_identity, "channels": channels, "status": "complete", "diagnostics": [],
             "spin_assignment": "GBW channel order" if binary else "native HFTyp and matching operator/basis dimensions", "native_precision": dict(precision)}
    source = {"mo_block_id": block_id, "mo_source": source_identity, "basis_block_index": 0,
              "basis_source_start_line": None, "geometry": geometry, "expected_ao_count": n_ao,
              "reported_reference_type": "SAVED", "resolved_reference_type": "SAVED", "spin_layout": "saved_orbitals",
              "occupation_sum": occupation_sum, "reported_electrons": None, "reported_electrons_source": None,
              "electron_count_matches": None, "reported_alpha_electrons": None, "reported_beta_electrons": None,
              "occupation_density_validation": occupation_validation,
              "reported_multiplicity": multiplicity, "reported_relativistic_method": None,
              "channels": [{"id": channel["id"], "spin": channel["spin"], "shape": channel["shape"],
                            "status": "complete", "occupation_sum": math.fsum(channel["occupations"])} for channel in channels],
              "spin_density_reconstruction": {"status": "not_inferred", "convention": None},
              "native_wavefunction": native, "status": "native_data_consistent", "diagnostics": [],
              "association": "basis, coordinates and saved orbitals from one official native export; selected AO density keeps its own identity",
              "numerical_field_validation": "not_performed"}
    if binary:
        source["association"] = "GBW basis, coordinates and orbitals with exact companion identity"
    return {"molecular_orbitals": {"schema_version": 1, "index_base": 0, "coefficient_layout": "ao_rows_by_mo_columns",
                                   "energy_units": "Eh", "occupation_units": "electrons", "blocks": [block]},
            "basis_definitions": {"schema_version": 1, "blocks": [basis]},
            "wavefunction_sources": {"schema_version": 1, "sources": [source], "selected_source": None,
                                     "field_evaluation": "not_performed_by_parser"}}


def read_native_wavefunction(path: str | Path, *, source_name: str | None = None,
                             density_names: Sequence[str] | None = None) -> dict:
    """Load supported binaries through Parser or decode a supplied ORCA export.

    GBW, NATORBS, QRO, UNO, LOC and density paths use the binary reader.
    Density paths require a sequence of exact ``density_names`` and the parent
    GBW. For repeated access use ``open_reader("binary")`` directly. JSON
    and MessagePack paths use ``parse_native_wavefunction``. Neither route
    launches a utility. Both return the Parser field source dictionary.

    Unsupported extensions raise NativeWavefunctionError. Validation and
    I/O failures propagate. Arrays returned by direct reads may retain
    file mappings until the last reference is released.
    """
    path = Path(path)
    if path.suffix.lower() in {".gbw", ".natorbs", ".qro", ".uno", ".loc", ".densities", ".densitiesinfo"}:
        from . import open_reader
        with open_reader("binary") as reader:
            return reader.wavefunction(path, density_names=density_names, source_name=source_name)
    if path.suffix.lower() not in {".json", ".msgpack", ".msgpck"}:
        raise NativeWavefunctionError("Expected a supported orbital file, density, JSON or MessagePack export.")
    return parse_native_wavefunction(path.read_bytes(), source_name=source_name or str(path), density_names=density_names)


def _matching_geometry(native: Mapping, printed: Mapping) -> float | None:
    if native.get("units") != "bohr" or printed.get("units") != "bohr" or printed.get("status") != "available":
        return None
    native_atoms, printed_atoms = native.get("atoms"), printed.get("atoms")
    if not isinstance(native_atoms, list) or not isinstance(printed_atoms, list) or not native_atoms or len(native_atoms) != len(printed_atoms):
        return None
    deviation = 0.0
    for left, right in zip(native_atoms, printed_atoms):
        if left.get("index") != right.get("index") or left.get("element") != right.get("element"):
            return None
        for axis in ("x", "y", "z"):
            try:
                delta = abs(_real(left.get(axis), "Native coordinate") - _real(right.get(axis), "Printed coordinate"))
            except NativeWavefunctionError:
                return None
            if delta > 5e-6:
                return None
            deviation = max(deviation, delta)
    return deviation


def bind_native_output_context(native_data: dict, parsed_data: Mapping) -> dict:
    """Attach independently printed electron counts after geometry and basis checks.

    Mutate and return ``native_data`` without copying its AO or MO arrays.
    Use only source-scoped printed declarations. A separate file header
    or final geometry may refer to another job. Occupation consistency
    alone cannot verify orthonormality or a correlated density's integral.
    """
    printed_sources = (parsed_data.get("wavefunction_sources") or {}).get("sources", [])
    printed_bases = (parsed_data.get("basis_definitions") or {}).get("blocks", [])
    for source in (native_data.get("wavefunction_sources") or {}).get("sources", []):
        native = source.get("native_wavefunction")
        if not isinstance(native, dict):
            continue
        # A rebind must never retain an earlier context after a failed match.
        source.update(reported_electrons=None, reported_electrons_source=None,
                      reported_electrons_source_line=None, electron_count_matches=None,
                      expected_count_source=None, reported_relativistic_method=None,
                      reported_relativistic_method_source_line=None)
        validation = source["occupation_density_validation"]
        validation.update(expected_electrons=None, electron_count_matches=None)
        validation.pop("difference_from_expected_electrons", None)
        validation["status"] = "independent_electron_count_required" if validation["physical_range_valid"] else "invalid_occupations"
        validation["reason"] = ("Saved occupations require an independently validated electron count and orbital normalization before density reconstruction."
                                if validation["physical_range_valid"] else
                                "Saved occupations exceed the native operator's physical range; orbital coefficients are retained.")
        natural = native.get("natural_orbital_source")
        if natural is not None:
            natural["density_from_occupations"] = False
        evidence = native["electron_count_evidence"]
        evidence.update(status="unavailable", expected_electrons=None, source=None)
        matches = []
        for candidate in printed_sources:
            if candidate.get("native_wavefunction") or candidate.get("expected_ao_count") != source.get("expected_ao_count"):
                continue
            count = candidate.get("reported_electrons")
            line = candidate.get("reported_electrons_source_line")
            if (isinstance(count, bool) or not isinstance(count, (int, float)) or not math.isfinite(count)
                    or count < 0 or not float(count).is_integer() or isinstance(line, bool)
                    or not isinstance(line, int) or line < 1):
                continue
            bases = [basis for basis in printed_bases if basis.get("block_index") == candidate.get("basis_block_index")]
            if len(bases) != 1 or bases[0].get("status") != "complete" or (bases[0].get("counts") or {}).get("spherical_ao_count") != source.get("expected_ao_count"):
                continue
            deviation = _matching_geometry(source.get("geometry", {}), candidate.get("geometry", {}))
            if deviation is not None:
                matches.append((candidate, deviation))
        values = {candidate["reported_electrons"] for candidate, _ in matches}
        if len(values) != 1:
            evidence["reason"] = ("Matched printed sources disagree on the independently reported electron count."
                                  if values else "No line-backed printed electron count has matching geometry and a complete basis with the same AO count.")
            native["output_context_binding"] = {"status": "ambiguous" if values else "unavailable",
                                                 "reason": evidence["reason"], "matching_source_count": len(matches)}
            continue
        count = float(next(iter(values)))
        count_source = {"kind": "independent_printed_electron_count", "section": "wavefunction_sources",
                        "source_lines": sorted({candidate["reported_electrons_source_line"] for candidate, _ in matches}),
                        "mo_block_ids": list(dict.fromkeys(candidate.get("mo_block_id") for candidate, _ in matches)),
                        "geometry_tolerance_bohr": 5e-6, "maximum_coordinate_difference_bohr": max(delta for _, delta in matches),
                        "matched_ao_count": source["expected_ao_count"]}
        agrees = abs(source["occupation_sum"] - count) <= 1e-6 * max(1, count)
        source.update(reported_electrons=count, reported_electrons_source="independent printed NEL with matching geometry and complete basis AO count",
                      reported_electrons_source_line=count_source["source_lines"][0] if len(count_source["source_lines"]) == 1 else None,
                      expected_count_source=count_source, electron_count_matches=agrees)
        evidence.update(status="independently_bound", expected_electrons=count, source=count_source,
                        reason="Printed NEL is associated through matching coordinates, atom identities and complete basis AO count; saved occupations are not the electron-count source.")
        validation.update(expected_electrons=count, electron_count_matches=agrees,
                          difference_from_expected_electrons=source["occupation_sum"] - count)
        if validation["physical_range_valid"]:
            validation["status"] = "count_consistent_pending_orbital_validation" if agrees else "electron_count_mismatch"
            validation["reason"] = ("Saved occupations match the independent electron count; orbital normalization still requires engine validation."
                                    if agrees else f"Saved occupations sum to {source['occupation_sum']:.12g}, but the independently bound printed electron count is {count:.12g}; occupation-derived density is unavailable.")
        if natural is not None:
            natural["density_from_occupations"] = bool(agrees and validation["physical_range_valid"])
        relativities = {candidate.get("reported_relativistic_method") for candidate, _ in matches}
        if len(relativities) == 1 and None not in relativities:
            source["reported_relativistic_method"] = next(iter(relativities))
            relativity_lines = {candidate.get("reported_relativistic_method_source_line") for candidate, _ in matches}
            if len(relativity_lines) == 1:
                source["reported_relativistic_method_source_line"] = next(iter(relativity_lines))
        native["output_context_binding"] = {"status": "matched", "matching_source_count": len(matches),
                                             "expected_count_source": count_source,
                                             "relativistic_method_status": "matched" if source["reported_relativistic_method"] is not None else "unavailable_or_ambiguous"}
    return native_data
