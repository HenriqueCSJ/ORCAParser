"""Reader ownership and optional-dependency boundaries for parser-owned CUBE IO."""

import ast
from pathlib import Path
import subprocess
import sys

import pytest

from orca_parser import cube
from orca_workbench import volumes


TEXT = """Analytic reader fixture, not a calculation
Z fastest; scalar units declared by caller
1 0 0 0
-2 1 0 0
-2 0 1 0
-2 0 0 1
1 1 0 0 0
0 1 2 3 4 5 6 7
"""


def test_workbench_reuses_exact_parser_reader_model_and_errors_without_second_grammar():
    assert volumes.parse_cube is cube.parse_cube
    assert volumes.read_cube is cube.read_cube
    assert volumes.Volume is cube.Volume
    assert volumes.VolumeError is cube.VolumeError
    assert volumes.VolumeDependencyError is cube.VolumeDependencyError
    assert cube.parse_cube.__module__ == "orca_parser.cube"
    tree = ast.parse(Path(volumes.__file__).read_text(encoding="utf-8"))
    definitions = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    assert not definitions & {"Volume", "VolumeError", "parse_cube", "read_cube", "_parse_scalar_values"}


def test_public_parser_reader_retains_order_identity_units_and_immutable_source(tmp_path):
    source = tmp_path / "fixture.cube"
    source.write_bytes(TEXT.encode("utf-8"))
    field = cube.read_cube(source, kind="electron-density", units="e/angstrom^3")
    assert field.__class__ is cube.Volume
    assert field.values.shape == (2, 2, 2)
    assert field.values[1, 0, 1] == 5
    assert not field.values.flags.writeable
    assert field.metadata()["integral"] == 28
    assert field.metadata()["integral_units"] == "e"
    assert field.source["path"] == str(source.resolve())
    assert field.label == "fixture.cube"
    source.write_text("changed after parsing", encoding="utf-8")
    assert field.original_cube == TEXT
    assert "".join(volumes.cube_chunks(field)) == TEXT


def test_public_parser_reader_applies_file_and_grid_limits(tmp_path):
    source = tmp_path / "fixture.cub"
    source.write_bytes(TEXT.encode("utf-8"))
    with pytest.raises(cube.VolumeError, match="input size limit"):
        cube.read_cube(source, max_input_bytes=16)
    with pytest.raises(cube.VolumeError, match="sample"):
        cube.read_cube(source, max_grid_points=4)
    with pytest.raises(cube.VolumeError, match="does not exist"):
        cube.read_cube(tmp_path / "missing.cube")
    with pytest.raises(cube.VolumeError, match="Gaussian CUBE"):
        cube.read_cube(tmp_path / "not-a-cube.out")


def test_parser_startup_without_numpy_remains_available_and_cube_error_is_actionable():
    script = """
import importlib.abc
import sys
class BlockNumpy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'numpy' or fullname.startswith('numpy.'):
            raise ImportError('simulated optional NumPy absence')
sys.meta_path.insert(0, BlockNumpy())
from orca_parser import ORCAParser
from orca_parser.cube import parse_cube, VolumeDependencyError
assert callable(ORCAParser)
assert 'orca_workbench.volumes' not in sys.modules
try:
    parse_cube('not examined before dependency check')
except VolumeDependencyError as error:
    assert 'NumPy' in str(error) and 'ORCAParser' in str(error)
else:
    raise AssertionError('missing optional NumPy did not produce a dependency error')
print('OK:no_numpy_parser_startup')
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "OK:no_numpy_parser_startup" in result.stdout


def test_cube_reader_does_not_import_workbench_or_surface_engine():
    script = """
import sys
from orca_parser.cube import parse_cube
text = sys.stdin.read()
field = parse_cube(text)
assert field.values.size == 8
assert 'orca_workbench.volumes' not in sys.modules
assert not any(name == 'skimage' or name.startswith('skimage.') for name in sys.modules)
assert not any(name == 'scipy' or name.startswith('scipy.') for name in sys.modules)
print('OK:parser_only_cube_read')
"""
    result = subprocess.run([sys.executable, "-c", script], input=TEXT, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "OK:parser_only_cube_read" in result.stdout
