"""Optional precompiled validation kernels, backed by NumPy on other platforms."""

import ctypes as ct
import os
import sys
from pathlib import Path
import numpy as np

from .orca_core import __version__


def _library_path():
    import platform

    name = "_orca_native.dll" if os.name == "nt" else "_orca_native.so"
    if os.environ.get("ORCA_READER_NATIVE_DIR"):
        return Path(os.environ["ORCA_READER_NATIVE_DIR"]).resolve() / name
    bundled = Path(__file__).resolve().with_name(name)
    if bundled.is_file():
        return bundled
    # A per-user build can serve both Parser and Workbench, including
    # read-only installs. Never compile at import time or inside a sync root.
    local = os.environ.get("LOCALAPPDATA") if os.name == "nt" else os.environ.get("XDG_CACHE_HOME")
    return (
        Path(local or Path.home() / ".cache")
        / "ORCAParser"
        / "binary"
        / __version__
        / platform.machine()
        / name
    )


LIBRARY = _library_path()


def _load(path):
    lib = ct.CDLL(str(path))
    lib.orca_abi.argtypes = []
    lib.orca_abi.restype = ct.c_int
    if lib.orca_abi() != 3301:
        raise ValueError("wrong native reader ABI")
    lib.orca_finite.argtypes = [ct.c_void_p, ct.c_size_t]
    lib.orca_finite.restype = ct.c_int
    lib.orca_symmetric.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_double, ct.c_int]
    lib.orca_symmetric.restype = ct.c_int
    good = np.array([1.0, 0.0, 0.0, 1.0])
    bad = np.array([np.inf, 0.0, 0.0, np.nan])
    if (
        not lib.orca_finite(good.ctypes.data, 4)
        or lib.orca_finite(bad.ctypes.data, 4)
        or not lib.orca_symmetric(good.ctypes.data, 2, 1.0e-8, 0)
        or lib.orca_symmetric(bad.ctypes.data, 2, 1.0e-8, 0)
    ):
        raise ValueError("native reader failed its startup self-test")
    return lib


def _backend():
    mode = os.environ.get("ORCA_READER_ENGINE", "auto")
    if mode not in ("auto", "numpy", "native"):
        raise ValueError("ORCA_READER_ENGINE must be auto, numpy or native")
    if mode == "numpy":
        return None
    try:
        if sys.byteorder != "little":
            raise ValueError("native reader requires little endian")
        if LIBRARY.is_file() or mode == "native":
            return _load(LIBRARY)
    except (AttributeError, ValueError, OSError):
        if mode == "native":
            raise
    return None


_lib = _backend()
ENGINE = "native" if _lib is not None else "numpy"


def finite_scan(c):
    """Check float64 coefficient blocks natively, returning None for portable fallback."""
    if _lib is None or c.dtype != np.float64 or c.ndim != 3:
        return None
    for a in c:
        if not (a.flags.c_contiguous or a.flags.f_contiguous):
            return None
        if not _lib.orca_finite(a.ctypes.data, a.size):
            return False
    return True


def symmetry_scan(d, strict=False):
    """Check finite symmetric float64 matrices, returning None for portable fallback.

    The absolute tolerance is 1e-8. Set ``strict=True`` to reject equality at the bound.
    """
    if (
        _lib is None
        or d.ndim != 2
        or d.shape[0] != d.shape[1]
        or d.dtype != np.float64
        or not (d.flags.c_contiguous or d.flags.f_contiguous)
    ):
        return None
    return bool(_lib.orca_symmetric(d.ctypes.data, len(d), 1.0e-8, int(strict)))
