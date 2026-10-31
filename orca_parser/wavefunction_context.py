"""Shared source boundaries for printed orbital, basis and geometry records."""
import re
from typing import Any, Iterator

_JOB_BOUNDARY = re.compile(
    r"^\s*(?:Program Version\s+\d|\$new_job\b|(?:ORCA\s+)?JOB NUMBER\s+\d|"
    r"\*+\s*(?:ORCA\s+)?JOB NUMBER\s+\d|\*+\s*O\s+R\s+C\s+A\s*\*)",
    re.IGNORECASE,
)
_OUTPUT_HASH_LABEL = re.compile(r"^\s*#\((?:Roots|Configurations|CSFs)\)\s+\.{3,}\s+\d+\s*$", re.I)


def is_wavefunction_job_boundary(line: str) -> bool:
    """Echoed input lines are not executable job boundaries."""
    return _JOB_BOUNDARY.match(line) is not None


def iter_wavefunction_output(lines: list[str]) -> Iterator[tuple[int, str]]:
    """Exclude echoed/commented input and raw percent blocks from state evidence.

    A requested input option is not proof of the reference actually calculated.
    Real ORCA input echoes are prefixed with ``|``; raw input blocks sometimes
    appear in concatenated excerpts and must not become effective SCF metadata.
    """
    in_input_block = False
    for index, line in enumerate(lines):
        stripped = line.strip()
        output_hash_label = bool(_OUTPUT_HASH_LABEL.fullmatch(line))
        if not stripped or stripped.startswith(("|", "!")) or (stripped.startswith("#") and not output_hash_label):
            continue
        if is_wavefunction_job_boundary(line):
            in_input_block = False
        if stripped.startswith("%"):
            in_input_block = not bool(re.search(r"\bend\s*(?:#.*)?$", stripped, re.I))
            continue
        if in_input_block:
            if re.fullmatch(r"end\s*(?:#.*)?", stripped, re.I):
                in_input_block = False
            continue
        yield index, line if output_hash_label else line.split("#", 1)[0]


_COUNT = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))"
_STATE_FIELDS = {
    "reported_electrons": re.compile(r"^\s*Number of Electrons\s+NEL\s*\.+\s*" + _COUNT + r"\s*$", re.I),
    "reported_multiplicity": re.compile(r"^\s*Multiplicity\s+Mult\s*\.+\s*" + _COUNT + r"\s*$", re.I),
    "reported_alpha_electrons": re.compile(r"^\s*Number of Alpha Electrons\s*(?:NAlpha\s*)?[.:=]+\s*" + _COUNT + r"\s*$", re.I),
    "reported_beta_electrons": re.compile(r"^\s*Number of Beta Electrons\s*(?:NBeta\s*)?[.:=]+\s*" + _COUNT + r"\s*$", re.I),
}
_ROHF_CASE = re.compile(r"^\s*ROHF(?:_|\s+)case\s*[.:=]+\s*(HIGHSPIN|CAHF|SAHF|USER_CSF|AF_CSF|USER)\s*$", re.I)
_REPORTED_REFERENCE = re.compile(r"^\s*(?:HFTyp|hf_type|Hartree[- ]Fock\s+type(?:\s+HFTyp)?|SCF\s+type|Reference\s+(?:type|wavefunction))\s*[.:=]*\s*(ROHF|ROKS|RHF|RKS|UHF|UKS|CASSCF)\s*$", re.I)
_RELATIVISTIC_METHOD = re.compile(r"^\s*Relativistic\s+Method\s*[.:=]+\s*(X2C|DKH(?:\s*\d+)?|ZORA|IORA|NONE|NON[- ]?RELATIVISTIC)\s*$", re.I)
_RELATIVISTIC_METHOD_LABEL = re.compile(r"^\s*Relativistic\s+Method\s*[.:=]+", re.I)


def update_wavefunction_state(state: dict[str, Any], line: str, line_number: int) -> dict[str, Any] | None:
    """Record effective output declarations; never infer occupations from N/M.

    In particular ``N(Alpha)`` and ``N(Beta)`` in DFT components are numerical
    quadrature integrals, not exact target spin electron counts.
    """
    text = line.lstrip()
    # Large PrintMOs outputs contain millions of numeric AO rows. They cannot
    # carry any of these state declarations, so do not run all metadata regexes.
    if not text or text[0] not in "NnMmRrOoCcHhSs*":
        return None
    reference_match = _REPORTED_REFERENCE.fullmatch(line)
    reference = None
    if reference_match:
        reference = {"type": reference_match[1].upper(), "line": line_number, "raw": line.strip()}
        for key in ("rohf_case", "reported_alpha_electrons", "reported_beta_electrons", "orbital_context"):
            state.pop(key, None)
        if reference["type"] == "CASSCF":
            state["orbital_context"] = {"value": "multiconfigurational", "source_line": line_number}
    for key, pattern in _STATE_FIELDS.items():
        match = pattern.fullmatch(line)
        if match:
            value = float(match[1])
            state[key] = {"value": int(value) if key == "reported_multiplicity" and value.is_integer() else value,
                          "source_line": line_number, "raw": line.strip()}
    match = _ROHF_CASE.fullmatch(line)
    if match:
        state["rohf_case"] = {"value": match[1].upper(), "source_line": line_number, "raw": line.strip()}
    match = _RELATIVISTIC_METHOD.fullmatch(line)
    if match:
        method = re.sub(r"[-\s]", "", match[1].upper())
        state["reported_relativistic_method"] = {"value": method, "source_line": line_number, "raw": line.strip()}
    elif _RELATIVISTIC_METHOD_LABEL.match(line):
        # A later unsupported declaration must not retain an older recognized
        # method. This metadata describes the Hamiltonian, not picture change.
        state.pop("reported_relativistic_method", None)
    text = line.strip().strip("* -")
    if re.match(r"^(?:ORCA-CASSCF|CAS-SCF ITERATIONS)\b", text):
        state["orbital_context"] = {"value": "multiconfigurational", "source_line": line_number}
        # A preceding SCF guess is not the reference identity of optimized CAS
        # orbitals. Keep the effective CASSCF declaration for the following MOs.
        for key in ("rohf_case", "reported_alpha_electrons", "reported_beta_electrons"):
            state.pop(key, None)
        reference = {"type": "CASSCF", "line": line_number, "raw": line.strip()}
        if text.upper() == "ORCA-CASSCF":
            state["casscf_calculation"] = {"source_line": line_number}
    return reference
