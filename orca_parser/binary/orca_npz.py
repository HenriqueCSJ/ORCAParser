"""Lossless NumPy archives. Accelerate large entries when a local libdeflate exists."""

import ctypes as ct
import os
from pathlib import Path
import sys
import zipfile
import zlib
import numpy as np

_MIN = 96 * 1024
_MAX = 32 * 1024 * 1024


def _load():
    if os.environ.get("ORCA_READER_ZIP", "auto") == "numpy":
        return None
    if os.name == "nt":
        candidates = [
            Path(sys.prefix) / "Library" / "bin" / name for name in ("deflate.dll", "libdeflate.dll")
        ]
    elif sys.platform.startswith("linux"):
        candidates = ["libdeflate.so.0"]
    else:
        return None
    for path in candidates:
        try:
            dll = ct.CDLL(str(path))
            ptr, size = ct.c_void_p, ct.c_size_t

            def bind(name, result, *args):
                fn = getattr(dll, "libdeflate_" + name)
                fn.restype = result
                fn.argtypes = args
                return fn

            api = (
                bind("alloc_compressor", ptr, ct.c_int),
                bind("deflate_compress", size, ptr, ptr, size, ptr, size),
                bind("deflate_compress_bound", size, ptr, size),
                bind("free_compressor", None, ptr),
            )
            raw = bytearray(b"0123456789ABCDEF" * 256)
            if zlib.decompress(_deflate(api, raw), -15) == raw:
                return api
        except (OSError, AttributeError, MemoryError, zlib.error, ValueError):
            pass
    return None


def _deflate(api, raw):
    alloc, compress, bound, free = api
    compressor = alloc(1)
    if not compressor:
        raise MemoryError("libdeflate workspace")
    try:
        src = (ct.c_ubyte * len(raw)).from_buffer(raw)
        capacity = bound(compressor, len(raw))
        if not 0 < capacity <= 2 * len(raw) + 65536:
            raise ValueError("invalid compression bound")
        buf = (ct.c_ubyte * capacity)()
        used = compress(compressor, src, len(raw), buf, capacity)
        if not 0 < used <= capacity:
            raise ValueError("libdeflate failed")
        return memoryview(buf).cast("B")[:used]
    finally:
        free(compressor)


_API = _load()


class _Member:
    """One independent raw deflate stream per ZIP member, no shared workspace."""

    def __init__(self):
        self.buf = bytearray()

    def compress(self, data):
        """Buffer one chunk until the complete ZIP member is ready for compression."""
        self.buf.extend(memoryview(data).cast("B"))
        return b""

    def flush(self):
        """Compress the accumulated member into one raw deflate stream."""
        return _deflate(_API, self.buf)


def savez_compressed(stream, **fields):
    """Write ordinary .npz. Standard zipfile owns ZIP64, names, CRC and offsets."""
    if _API is None:
        return np.savez_compressed(stream, **fields)
    with zipfile.ZipFile(stream, mode="w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for name, value in fields.items():
            a = np.asanyarray(value)
            if a.dtype.hasobject:
                raise ValueError("object arrays cannot be exported")
            with archive.open(name + ".npy", "w", force_zip64=True) as out:
                # CPython's writer accepts an independent compressor. If this
                # private attribute is absent use the stock compressor untouched.
                if _MIN <= a.nbytes <= _MAX and isinstance(getattr(out, "_compressor", None), _ZLIB_TYPE):
                    out._compressor = _Member()
                np.lib.format.write_array(out, a, allow_pickle=False)


_ZLIB_TYPE = type(zlib.compressobj())
