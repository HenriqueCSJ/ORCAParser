from __future__ import annotations

import json
from pathlib import Path

from orca_parser import ORCAParser
from orca_parser.output.markdown_writer import (
    _table,
    prepare_comparison_dataset,
    write_comparison,
)


def _charge_dataset(
    source: str,
    symbols: list[str],
    charges: list[float],
) -> dict:
    return {
        "source_file": source,
        "context": {
            "atom_symbols": symbols,
            "is_uhf": False,
            "reference_type": "RHF",
        },
        "metadata": {
            "job_name": Path(source).stem,
            "method": "DFT",
            "basis_set": "def2-SVP",
            "charge": 0,
            "multiplicity": 1,
        },
        "scf": {"final_single_point_energy_Eh": -1.0},
        "mulliken": {
            "atomic_charges": [
                {"atom_index": index, "symbol": symbol, "charge": charge}
                for index, (symbol, charge) in enumerate(zip(symbols, charges))
            ]
        },
    }


def test_table_pads_ragged_rows_instead_of_raising_index_error() -> None:
    rendered = _table(
        [
            ("job", "a", "b"),
            ("short", "1"),
            ("full", "2", "3"),
        ]
    )

    lines = rendered.splitlines()
    assert len({line.count("|") for line in lines}) == 1
    assert "| short | 1 |" in rendered


def test_charge_comparison_aligns_different_atom_counts_and_marks_missing_values(
    tmp_path: Path,
) -> None:
    datasets = [
        _charge_dataset("family/large.out", ["C", "H", "H"], [-0.2, 0.1, 0.1]),
        _charge_dataset("family/small.out", ["C", "H"], [-0.1, 0.1]),
    ]
    comparison_path = tmp_path / "comparison.md"

    write_comparison(datasets, comparison_path)

    text = comparison_path.read_text(encoding="utf-8")
    assert "## Mulliken Charges" in text
    assert "Atoms are aligned by 1-based output index" in text
    assert "H3" in text
    small_row = next(
        line
        for line in text.splitlines()
        if "small.out" in line and "-0.1000" in line
    )
    assert "—" in small_row


def test_cli_comparison_snapshot_omits_large_payloads_without_changing_report(
    tmp_path: Path,
) -> None:
    data = _charge_dataset("archive/job.out", ["C", "H"], [-0.1, 0.1])
    data["density_analysis"] = {
        "unused_bulk": ["large-report-only-payload" * 100 for _ in range(1000)]
    }
    data["tddft"] = {
        "excited_state_optimization": {
            "input_block": "tddft",
            "target_root": 1,
            "followiroot": True,
            "cycle_records": [{"cycle": index} for index in range(1000)],
        },
        "trajectory": [{"step": index} for index in range(1000)],
    }

    snapshot = prepare_comparison_dataset(data)

    assert "density_analysis" not in snapshot
    assert snapshot["tddft"] == {
        "excited_state_optimization": {
            "input_block": "tddft",
            "target_root": 1,
            "followiroot": True,
        }
    }
    assert any(key.startswith("__orca_pre_rendered") for key in snapshot)
    assert len(json.dumps(snapshot)) < len(json.dumps(data)) // 10

    second = _charge_dataset("archive/second.out", ["C", "H"], [-0.2, 0.2])
    full_path = tmp_path / "full.md"
    compact_path = tmp_path / "compact.md"
    write_comparison([data, second], full_path)
    write_comparison(
        [snapshot, prepare_comparison_dataset(second)],
        compact_path,
    )
    assert compact_path.read_bytes() == full_path.read_bytes()


def test_parser_can_release_raw_lines_without_losing_parsed_data() -> None:
    parser = ORCAParser("synthetic.out")
    parser._lines = ["large", "raw", "buffer"]
    parser.data = {"scf": {"final_single_point_energy_Eh": -1.0}}

    parser.release_source_lines()

    assert parser._lines == []
    assert parser.data["scf"]["final_single_point_energy_Eh"] == -1.0
