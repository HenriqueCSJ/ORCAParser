"""Check discoverability and selection rules without opening any calculation files."""

from importlib import import_module
import subprocess
import sys

import pytest


def test_binary_help_without_optional_packages():
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-m", "orca_parser.binary", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    text = result.stdout
    assert "python -m orca_parser.binary files" in text
    assert "python -m orca_parser.binary states" in text
    assert "python -m orca_parser.binary matrices" in text
    assert "__main__.py" not in text
    for tool in ("read_gbw", "read_densities", "cis_reader", "companion_reader", "build_native"):
        assert f"python -m orca_parser.binary.{tool} --help" in text


@pytest.mark.parametrize(
    "module,args,terms",
    [
        ("orca_batch", "files", ("GBW-family", ".hess", "--reference", "inclusive", "QRO")),
        ("orca_batch", "matrices", (".densitiesinfo", "exact index name", "SQLite")),
        ("orca_batch", "states", ("FIRST:LAST", "With --mult", "zero-based", "unindexed", "matching .out")),
        ("read_gbw", "", ("run.gbw info", "run.gbw grid", "orbital semantics")),
        ("read_gbw", "run.gbw info", ("indexed CAS roots", "both stored vectors")),
        ("read_gbw", "run.nto pairs", ("mirrored", "zero-based", "threshold")),
        ("read_gbw", "run.qro verify", ("orthonormality", "QRO")),
        ("read_gbw", "run.nto extract", ("one-based", "NTO pair", "New .npz")),
        ("read_gbw", "run.gbw state", ("density index", "--mult", "--root", "New .npz")),
        ("read_gbw", "run.gbw grid", ("channel 0", "bohr", "sampling.json", "--cube-only")),
        ("read_densities", "", ("run.densities list", "run.gbw --qd verify", "unindexed")),
        ("read_densities", "run.gbw matrix", ("exact name", "suffix", "New .npz")),
        ("read_densities", "run.gbw state", ("zero-based", "inclusive", "Omit with --qd")),
        ("read_densities", "run.gbw verify", ("printed populations", "rotations")),
        ("cis_reader", "", ("singlet TDA", "one-based", "Requires --state", "Excludes --reference")),
        ("companion_reader", "", (".opt", ".hess", ".engrad", "_property.txt", "metadata_json")),
        ("build_native", "", ("--cc", "ORCA_READER_NATIVE_DIR", "ORCA_READER_ENGINE", "Zig")),
    ],
)
def test_reader_help(monkeypatch, capsys, module, args, terms):
    tool = import_module(f"orca_parser.binary.{module}")
    monkeypatch.setattr(sys, "argv", ["__main__.py", *args.split(), "--help"])
    monkeypatch.setenv("COLUMNS", "140")
    with pytest.raises(SystemExit) as result:
        tool.main()
    assert result.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    command = "orca_parser.binary" if module == "orca_batch" else tool.__name__
    assert f"python -m {command}" in help_text
    assert "__main__.py" not in help_text
    for term in terms:
        assert term in help_text
