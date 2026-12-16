"""Keep Python help and Workbench OpenAPI aligned with the binary reader."""

import inspect

from fastapi import FastAPI

from orca_parser import binary, open_reader
from orca_parser.binary.cis_reader import CISIndex, State
from orca_parser.binary.companion_reader import Companion
from orca_parser.binary.density_reader import Block
from orca_parser.binary.gbw import GBW, Shell
from orca_parser.binary.orca_batch import _Matrices, _States
from orca_workbench.native_wavefunctions import NativeWavefunctions
from orca_workbench.volume_api import install_volume_routes
from orca_workbench.wavefunction_api import install_wavefunction_routes


def test_public_reader_help_and_returned_objects():
    """Check the functions users import and the public methods of returned records."""
    objects = [
        open_reader,
        CISIndex,
        State,
        Companion,
        Block,
        GBW,
        Shell,
        _States.state,
        _Matrices.matrix,
        NativeWavefunctions,
    ]
    objects.extend(getattr(binary, key) for key in binary.__all__ if callable(getattr(binary, key)))
    for obj in objects:
        assert obj.__doc__, obj.__qualname__
        if not inspect.isclass(obj):
            continue
        # A dataclass without a docstring gets only its generated signature.
        assert not obj.__doc__.startswith(obj.__name__ + "("), obj.__name__
        for name, member in vars(obj).items():
            if not name.startswith("_") and (inspect.isfunction(member) or isinstance(member, property)):
                assert member.__doc__, f"{obj.__name__}.{name}"


def test_workbench_exposes_binary_selection_contract_in_openapi():
    """The interactive API manual should guide discovery, selection and retries."""
    app = FastAPI()
    queue = install_wavefunction_routes(app, jobs=object(), volumes=install_volume_routes(app))
    try:
        spec = app.openapi()
    finally:
        queue.close()
    paths = spec["paths"]
    inspection = paths["/api/jobs/{job_id}/binary"]["post"]["description"]
    assert "409" in inspection and "422" in inspection
    selection = spec["components"]["schemas"]["BinaryInspection"]["description"]
    assert "source_version" in selection and "zero-based" in selection
    saved = paths["/api/jobs/{job_id}/native-wavefunctions"]["post"]["description"]
    assert "binary" in saved and "native_source_id" in saved and "toolchain_id" in saved
    generation = spec["components"]["schemas"]["GenerateFieldRequest"]["description"]
    assert "source_route" in generation and "mo_block_id" in generation
