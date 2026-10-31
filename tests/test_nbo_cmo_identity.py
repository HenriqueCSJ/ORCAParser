from orca_parser.modules.nbo import NBOModule, _parse_cmo_analysis


def _cmo(label: str, index: int = 1) -> list[str]:
    return [
        " CMO: NBO Analysis of Canonical Molecular Orbitals",
        "",
        f"  MO {index:3d} (occ): orbital energy = -0.5 a.u.",
        f"               1.000*[  1]: {label}",
    ]


def test_last_cmo_at_end_of_retained_output_is_not_lost() -> None:
    entries = _parse_cmo_analysis(_cmo("LP ( 1) N 1"), 2)
    assert len(entries) == 1
    assert entries[0]["nbo_mo_index"] == 1
    assert entries[0]["orca_orbital_index"] == 0
    assert entries[0]["nbo_contributions"][0]["nbo_desc"] == "LP ( 1) N 1"


def test_cmo_terminator_does_not_duplicate_last_orbital() -> None:
    entries = _parse_cmo_analysis(_cmo("LP ( 1) N 1") + ["SECOND ORDER PERTURBATION"], 2)
    assert len(entries) == 1


def test_alpha_missing_cmo_cannot_borrow_beta_projection() -> None:
    lines = ["Alpha spin orbitals", "", "NATURAL BOND ORBITAL ANALYSIS, beta spin orbitals:", *_cmo("LP ( 1) O 2")]
    module = NBOModule({"is_uhf": True})
    alpha = module._parse_spin_nbo(lines, 0, "alpha")
    beta = module._parse_spin_nbo(lines, 2, "beta")
    assert not alpha.get("cmo_analysis")
    assert beta["cmo_analysis"][0]["nbo_contributions"][0]["nbo_desc"] == "LP ( 1) O 2"


def test_spin_boundary_preserves_each_channels_last_cmo() -> None:
    alpha_lines = ["Alpha spin orbitals", *_cmo("LP ( 1) N 1", 110)]
    lines = [*alpha_lines, "NATURAL BOND ORBITAL ANALYSIS, beta spin orbitals:", *_cmo("LP ( 1) O 2", 110)]
    module = NBOModule({"is_uhf": True})
    alpha = module._parse_spin_nbo(lines, 0, "alpha")["cmo_analysis"]
    beta = module._parse_spin_nbo(lines, len(alpha_lines), "beta")["cmo_analysis"]
    assert len(alpha) == len(beta) == 1
    assert alpha[0]["orca_orbital_index"] == beta[0]["orca_orbital_index"] == 109
    assert alpha[0]["nbo_contributions"][0]["nbo_desc"] == "LP ( 1) N 1"
    assert beta[0]["nbo_contributions"][0]["nbo_desc"] == "LP ( 1) O 2"
