"""Exercise offline help and the user-facing examples on small portable inputs."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

from orca_parser import manual

from .test_cis import sample
from .test_companion import _ENG
from .test_integration import indexed_source, make_unindexed


def test_offline_guides(capsys):
    """A topic resolves to the same canonical guide as the plugin help lists."""
    manual.main(["--list"])
    index = capsys.readouterr().out
    for topic in ("binary-reader", "native-fields", "internal-fields", "readme", "workbench"):
        assert topic in index
    manual.main(["binary", "--path"])
    path = Path(capsys.readouterr().out.strip())
    assert path.name == "BINARY_READER.md"
    manual.main(["BINARY_READER.md"])
    assert capsys.readouterr().out == path.read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        manual.main(["../README"])


def test_local_links_resolve():
    """Check Markdown links relative to the guide itself, including in wheels."""
    for guide in manual._catalog().values():
        targets = re.findall(r"\]\((?!https?://|#|mailto:)([^)]+)\)", guide.read_text(encoding="utf-8"))
        for target in targets:
            assert (guide.parent / target.split("#")[0]).is_file(), (guide.name, target)


@pytest.fixture
def example(tmp_path):
    path = indexed_source(tmp_path / "run.out")
    path.with_suffix(".cis").write_bytes(sample())
    path.with_suffix(".engrad").write_text(_ENG, encoding="ascii")
    return path


def run_example(example, *args):
    # Subprocesses isolate file mappings and keep the manual's example cache local.
    env = dict(
        os.environ,
        HOME=str(example.parent),
        USERPROFILE=str(example.parent),
        PYTHONPATH=str(Path(manual.__file__).resolve().parent.parent),
        PYTHONUTF8="1",
    )
    return subprocess.run(
        [sys.executable, "-B", *args],
        cwd=example.parent,
        env=env,
        capture_output=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    ).stdout


def test_python_examples(example):
    guides = manual._catalog()
    readme = guides["readme"].read_text(encoding="utf-8").split("## Direct binary and companion files")[1]
    reader = guides["binary-reader"].read_text(encoding="utf-8")
    snippets = re.findall(r"```python\n(.*?)```", readme + "\n" + reader, re.S)
    assert len(snippets) >= 4
    for snippet in snippets:
        run_example(example, "-c", snippet)


def test_reader_commands(example):
    manual_text = run_example(example, "-S", "-m", "orca_parser.manual", "binary")
    commands = re.findall(r"^python -m (orca_parser\.binary\S* .+)$", manual_text, re.M)
    assert len(commands) >= 9
    for qd in (False, True):
        if qd:
            make_unindexed(example)
        for command in commands:
            if ("--qd" in command) == qd:
                run_example(example, "-m", *command.split())
    directory = example.parent
    assert json.loads((directory / "states.jsonl").read_text())["mult"] == 2
    assert (directory / "selected-states/index.jsonl").is_file()
    for name in ("state1.npz", "gradient.npz"):
        with np.load(directory / name, allow_pickle=False) as data:
            assert data.files
