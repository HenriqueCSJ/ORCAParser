"""Check selected real outputs against independent printed-text observations.

Inputs are read only. No calculation is run and no parser export is written
beside an input. The JSON result is software validation, not scientific approval.
Private input selections belong outside version control.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orca_workbench.service import build_workbench_summary, parse_orca_file

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"


def validate(path: Path) -> dict:
    start = perf_counter()
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    checks = []
    failures = []

    def check(name, expected, observed):
        if isinstance(expected, float) and isinstance(observed, (int, float)):
            equal = abs(expected - observed) <= 1e-8
        else:
            equal = expected == observed
        checks.append(name)
        if not equal:
            failures.append({"check": name, "expected": expected, "observed": observed})

    # Admission is a completed-output policy, not a claim of convergence.
    admitted = any("ORCA TERMINATED NORMALLY" in line or "TOTAL RUN TIME" in line for line in lines[-50:])
    result = parse_orca_file(path, export_options=None)
    check("completed-output admission", "parsed" if admitted else "failed", result.status)
    if result.status != "parsed":
        return {"path": str(path), "status": "passed" if not failures else "failed",
                "checks": len(checks), "failures": failures, "parser_error": result.error,
                "normal_termination": any("ORCA TERMINATED NORMALLY" in line for line in lines[-50:]),
                "seconds": round(perf_counter() - start, 3)}
    data = result.data
    check("no section parse errors", [], sorted(key for key in data if key.endswith("_parse_error")))
    check("validation writes no exports", [], result.output_paths)
    energies = [float(match.group(1).replace("D", "E")) for line in lines
                if (match := re.search(r"FINAL SINGLE POINT ENERGY\s+(" + NUMBER + ")", line))]
    if energies:
        check("last printed final energy", energies[-1], data.get("scf", {}).get("final_single_point_energy_Eh"))
    cycles = [int(match.group(1)) for line in lines
              if (match := re.search(r"SCF CONVERGED AFTER\s+(\d+)\s+CYCLES", line))]
    if cycles:
        check("last SCF convergence count", cycles[-1], data.get("scf", {}).get("scf_cycles"))

    frequency_headers = [i for i, line in enumerate(lines) if line.strip() == "VIBRATIONAL FREQUENCIES"]
    if frequency_headers:
        frequencies = {}
        for line in lines[frequency_headers[-1] + 1:]:
            m = re.match(r"\s*(\d+):\s+(" + NUMBER + r")\s+cm\*\*-1", line)
            if m:
                frequencies[int(m.group(1))] = float(m.group(2))
            elif frequencies and not line.strip():
                break
        vibrations = data.get("vibrations", {})
        modes = {row["mode"]: row for row in vibrations.get("modes", [])}
        check("printed frequency mode identities", sorted(frequencies), sorted(modes))
        for mode, frequency in frequencies.items():
            check(f"mode {mode} frequency", frequency, modes.get(mode, {}).get("frequency_cm-1"))
        for label, field in [("IR SPECTRUM", "ir_spectrum"), ("RAMAN SPECTRUM", "raman_spectrum")]:
            headers = [i for i, line in enumerate(lines) if line.strip() == label]
            if not headers:
                continue
            raw_rows = []
            for line in lines[headers[-1] + 1:]:
                m = re.match(r"\s*(\d+):?\s+(" + NUMBER + r")\s+(" + NUMBER + r")", line)
                if m:
                    raw_rows.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
                elif raw_rows and not line.strip():
                    break
            parsed = vibrations.get(field, [])
            check(f"{label} row count", len(raw_rows), len(parsed))
            for raw, row in zip(raw_rows, parsed):
                check(f"{label} mode identity", raw[0], row.get("mode"))
                check(f"{label} frequency", raw[1], row.get("frequency_cm-1"))
                check(f"{label} intensity/activity", raw[2], row.get("epsilon_L_mol_cm" if label == "IR SPECTRUM" else "raman_activity"))
        gibbs = [float(m.group(1)) for line in lines
                 if (m := re.search(r"Final Gibbs free energy\s+\.{3}\s*(" + NUMBER + ")", line))]
        if gibbs:
            check("printed Gibbs free energy", gibbs[-1], vibrations.get("thermochemistry", {}).get("final_gibbs_free_energy_Eh"))

    scan = data.get("surface_scan", {})
    frames = {frame["frame"]: frame for frame in scan.get("structure_frames", [])}
    for row in scan.get("steps", []):
        if row.get("structure_frame") is not None:
            frame = frames.get(row["structure_frame"], {})
            check("scan geometry uses the same printed step", row["step"], frame.get("step"))
            check("scan geometry has every atom", frame.get("atom_count"), len(frame.get("atoms", [])))

    headings = [i for i, line in enumerate(lines) if line.strip() == "CARTESIAN COORDINATES (ANGSTROEM)"]
    if headings:
        raw_atoms = []
        for line in lines[headings[-1] + 2:]:
            m = re.fullmatch(r"\s*([A-Za-z][A-Za-z0-9]*)\s+(" + NUMBER + r")\s+(" + NUMBER + r")\s+(" + NUMBER + r")\s*", line)
            if m:
                raw_atoms.append((m.group(1), *(float(m.group(k)) for k in (2, 3, 4))))
            elif raw_atoms:
                break
        atoms = data.get("geometry", {}).get("cartesian_angstrom", [])
        check("last printed coordinate count", len(raw_atoms), len(atoms))
        for i, (raw, atom) in enumerate(zip(raw_atoms, atoms)):
            check(f"coordinate {i} symbol", raw[0], atom.get("symbol"))
            for value, key in zip(raw[1:], ("x_ang", "y_ang", "z_ang")):
                check(f"coordinate {i} {key}", value, atom.get(key))

    energy_headers = [i for i, line in enumerate(lines) if line.strip() == "CIS/TD-DFT TOTAL ENERGY"]
    blocks = data.get("tddft", {}).get("total_energy_blocks", [])
    if energy_headers:
        check("TDDFT total-energy block count", len(energy_headers), len(blocks))
        for n, (index, block) in enumerate(zip(energy_headers, blocks)):
            stop = energy_headers[n + 1] if n + 1 < len(energy_headers) else len(lines)
            boundary = next((i for i in range(index + 1, stop)
                             if re.search(r"(?:GEOMETRY )?OPTIMIZATION CYCLE\s+\d+", lines[i], re.I)), stop)
            for label, key in [("E(SCF)", "scf_energy_Eh"), ("E(tot)", "total_energy_Eh")]:
                values = [float(m.group(1)) for line in lines[index:boundary]
                          if (m := re.search(re.escape(label) + r"\s*=\s*(" + NUMBER + ")", line))]
                if values:
                    check(f"TDDFT block {n} {key}", values[0], block.get(key))
            roots = [int(m.group(1)) for line in lines[index:boundary]
                     if (m := re.match(r"\s*IROOT\s+(\d+)\s*$", line))]
            if roots:
                check(f"TDDFT block {n} root", roots[-1], block.get("current_iroot"))

    casscf = data.get("casscf", {})
    stages = [casscf, casscf.get("nevpt2", {}), casscf.get("nevpt2", {}).get("qd_nevpt2", {})]
    matched_totals = 0
    for stage in stages:
        for assignment in stage.get("state_assignments", []):
            correspondence = assignment.get("correspondence", {})
            match = correspondence.get("pt2_total", {})
            if match.get("status") != "matched":
                check("unmatched PT2 does not acquire an energy", False, "pt2_total_energy_Eh" in assignment)
                continue
            identity = match["identity"]
            line = lines[identity["source_line"] - 1]
            raw = re.match(r"\s*(\d+):\s+(\d+)\s+(\d+)\s+(" + NUMBER + ")", line)
            check("PT2 identity points to printed energy row", True, raw is not None)
            if raw:
                check("PT2 root", int(raw.group(2)), assignment.get("root"))
                check("PT2 multiplicity", int(raw.group(3)), assignment.get("multiplicity"))
                check("PT2 root energy", float(raw.group(4)), assignment.get("pt2_total_energy_Eh"))
                matched_totals += 1
    convergence = casscf.get("convergence", {})
    for event in convergence.get("status_evidence", []):
        check("CASSCF convergence evidence is printed", lines[event["source_line"] - 1].strip(), event["text"])

    summary = build_workbench_summary(data, path)
    if energies:
        check("Workbench final-energy summary", energies[-1], summary.energy_Eh)
    if result.parser:
        result.parser.release_source_lines()
    return {"path": str(path), "status": "passed" if not failures else "failed",
            "checks": len(checks), "failures": failures, "warnings": result.warnings,
            "sections": sorted(key for key in data if key not in {"source_file", "context"}),
            "matched_pt2_roots": matched_totals, "tddft_energy_blocks": len(blocks),
            "normal_termination": any("ORCA TERMINATED NORMALLY" in line for line in lines[-50:]),
            "seconds": round(perf_counter() - start, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files-from", type=Path, required=True, help="JSON list of selected output paths")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    paths = [Path(value) for value in json.loads(args.files_from.read_text(encoding="utf-8"))]
    if args.report.exists():
        parser.error("Report already exists; choose a fresh result path")
    rows = []
    for path in paths:
        try:
            row = validate(path)
        except Exception as exc:
            row = {"path": str(path), "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        rows.append(row)
        print(f"{row['status']}: {path.name}, {row.get('checks', 0)} checks, {row.get('seconds', 0)} s", flush=True)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({"results": rows}, indent=2), encoding="utf-8")
    return int(any(row["status"] != "passed" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
