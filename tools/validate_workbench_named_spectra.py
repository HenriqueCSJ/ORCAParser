"""Prepare retained view fixtures and independently check printed CASSCF spectra.

No parser or ORCA calculation is run. Inputs are previously captured responses
and the user's read-only output; reports/fixtures must stay outside the repo.
This scanner is an independent check of this retained fixture, not a second
production spectrum parser.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import statistics
import sys
from time import perf_counter


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def printed_spectra(path):
    contexts = {
        "CASSCF UV, CD spectra and dipole moments": "casscf",
        "CASSCF (NEVPT2 diagonal energies) UV, CD spectra and dipole moments": "casscf_nevpt2_diagonal",
        "QD-NEVPT2 UV, CD spectra and dipole moments": "qd_nevpt2",
        "QDPT WITH CASSCF DIAGONAL ENERGIES": "qdpt_casscf_diagonal_energies",
        "QDPT WITH NEVPT2 DIAGONAL ENERGIES": "qdpt_nevpt2_diagonal_energies",
        "QDPT WITH QD-NEVPT2 ENERGIES AND CI-VECTORS": "qdpt_qd_nevpt2_energies_and_ci_vectors",
    }
    lines = path.read_text(encoding="utf-8", errors="strict").splitlines()
    label = re.compile(r"(\d+)-(\d+(?:\.\d+)?)(\S+)")
    blocks, headers, context = {}, [], None
    fields = {
        "absorption": ["energy_eV", "energy_cm-1", "wavelength_nm", "oscillator_strength",
                       "dipole_strength_au2", "transition_dipole_x_au", "transition_dipole_y_au", "transition_dipole_z_au"],
        "cd": ["energy_eV", "energy_cm-1", "wavelength_nm", "rotatory_strength_1e40_cgs",
               "magnetic_dipole_x_au", "magnetic_dipole_y_au", "magnetic_dipole_z_au"],
    }
    for index, text in enumerate(lines):
        title = text.strip()
        if title in contexts:
            context = contexts[title]
        if "SPECTRUM" not in title or not ("ABSORPTION" in title or "CD " in title):
            continue
        header = re.fullmatch(r"(SOC CORRECTED )?(ABSORPTION|CD) SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS", title)
        assert header, f"Uncovered spectrum header at line {index + 1}: {title}"
        assert context, f"Unassigned spectrum at line {index + 1}"
        channel = "cd" if header[2] == "CD" else "absorption"
        if channel == "cd":
            assert "(1e40*cgs)" in " ".join(lines[index + 1:index + 5])
        rows, started = [], False
        for number, line in enumerate(lines[index + 1:], index + 2):
            if "->" not in line:
                if started:
                    break
                assert number < index + 12, f"Missing rows after line {index + 1}"
                continue
            started = True
            left, right = line.split("->")
            origin, tokens = left.strip(), right.split()
            target, values = tokens[0], tokens[1:]
            assert len(values) == len(fields[channel]), (number, values)
            row = {"from": origin, "to": target,
                   **dict(zip(fields[channel], (float(x.replace("D", "E")) for x in values))),
                   "spectrum_kind": f"{channel}_electric_dipole", "source_table": title,
                   "soc_corrected": bool(header[1])}
            for prefix, native in (("from", origin), ("to", target)):
                match = label.fullmatch(native)
                assert match, (number, native)
                row.update({f"{prefix}_label": native, f"{prefix}_root": int(match[1]),
                            f"{prefix}_multiplicity": float(match[2]), f"{prefix}_irrep": match[3]})
            rows.append(row)
        assert rows and channel not in blocks.setdefault(context, {}), (context, channel)
        blocks[context][channel] = rows
        headers.append({"line": index + 1, "block": context, "channel": channel, "rows": len(rows)})
    assert len(headers) == 12 and sum(item["rows"] for item in headers) == 2874
    return blocks, headers


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-root", type=Path, required=True)
    cli.add_argument("--fixtures-dir", type=Path, required=True)
    cli.add_argument("--out-dir", type=Path, required=True)
    cli.add_argument("--casscf-output", type=Path, required=True)
    cli.add_argument("--repeats", type=int, default=7)
    args = cli.parse_args()
    assert args.repeats >= 3
    source_root = args.source_root.resolve()
    assert not args.out_dir.resolve().is_relative_to(source_root)
    assert args.out_dir.resolve() != args.fixtures_dir.resolve(), "Preserve original fixtures"
    sys.path.insert(0, str(source_root))
    from orca_workbench.property_views import PropertyViewIndex

    expected, headers = printed_spectra(args.casscf_output)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {"source_root": str(source_root), "method": "retained responses; independent printed-row scanner; no reparsing", "printed_tables": headers, "cases": []}
    for name in ("casscf", "tddft", "frequencies"):
        fixture = read_json(args.fixtures_dir / f"{name}.json")
        payload = fixture["properties"]
        unchanged = json.dumps(payload, ensure_ascii=False)
        samples = []
        for _ in range(args.repeats):
            start = perf_counter()
            view = PropertyViewIndex(payload, fixture["catalog"]["revision"], fixture["job"])
            samples.append((perf_counter() - start) * 1000)
        old = fixture["catalog"]
        count = len(old["tables"])
        assert view.catalog["tables"][:count] == old["tables"], f"{name}: changed legacy identities/metadata"
        assert {**view.catalog, "tables": old["tables"]} == old
        row_count = 0
        for table in view.catalog["tables"]:
            original = payload["properties"][table["propertyKey"]]
            for part in table["segments"]:
                original = original[int(part)] if isinstance(original, list) else original[part]
            positions = [i for i, row in enumerate(original) if isinstance(row, dict)]
            page = view.table(table["id"], limit=10000)
            assert len(positions) <= 10000
            assert page["source_rows"] == positions
            assert page["rows"] == [original[i] for i in positions]
            assert all(row is original[i] for row, i in zip(page["rows"], positions))
            row_count += len(positions)
        if name == "casscf":
            canonical = payload["properties"]["casscf"]["spectra"]
            assert len(canonical) == len(expected) == 6
            zero_signs = 0
            for block in canonical:
                assert {channel: block[channel] for channel in ("absorption", "cd")} == expected[block["key"]], block["key"]
                for channel in ("absorption", "cd"):
                    for row, printed in zip(block[channel], expected[block["key"]][channel]):
                        zero_signs += sum(isinstance(value, (int, float)) and not isinstance(value, bool)
                                          and value == printed[field] == 0
                                          and math.copysign(1, value) != math.copysign(1, printed[field])
                                          for field, value in row.items())
            report["captured_zero_sign_normalizations"] = zero_signs
            assert len(view.catalog["tables"]) == count + 12
        else:
            assert len(view.catalog["tables"]) == count
        assert json.dumps(payload, ensure_ascii=False) == unchanged, "Projection mutated source data"
        fixture["catalog"] = view.catalog
        (args.out_dir / f"{name}.json").write_text(json.dumps(fixture, ensure_ascii=False), encoding="utf-8")
        report["cases"].append({"name": name, "legacy_tables": count, "tables": len(view.catalog["tables"]),
                                "records": row_count, "catalog_bytes": len(json.dumps(view.catalog, separators=(",", ":")).encode()),
                                "index_samples_ms": samples, "index_median_ms": statistics.median(samples)})
    (args.out_dir / "printed-spectra.json").write_text(json.dumps(expected, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
