"""Guard archived inputs and publish complete files without overwriting a peer."""

from __future__ import annotations
from contextlib import contextmanager, ExitStack
from pathlib import Path
import errno
import os
import stat
import sys
import tempfile


class ChangedInput(OSError):
    """The selected archive changed while it was being read."""


def identity(st):
    """Return device, inode, byte size and nanosecond modification and ctime fields."""
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


if os.name == "nt":
    import ctypes
    import msvcrt
    from ctypes import wintypes as wt

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _create = _kernel.CreateFileW
    _create.argtypes = (wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.LPVOID, wt.DWORD, wt.DWORD, wt.HANDLE)
    _create.restype = wt.HANDLE
    _close = _kernel.CloseHandle
    _close.argtypes = (wt.HANDLE,)
    _close.restype = wt.BOOL

    def _reader(path):
        # Existing files only. Share reads, deny concurrent writes and deletes.
        handle = _create(str(path), 0x80000000, 1, None, 3, 0x80, None)
        if handle == wt.HANDLE(-1).value:
            exc = ctypes.WinError(ctypes.get_last_error())
            exc.filename = str(path)
            raise exc
        try:
            fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except BaseException:
            _close(handle)
            raise
        try:
            return os.fdopen(fd, "rb")
        except BaseException:
            os.close(fd)
            raise
else:

    def _reader(path):
        return open(path, "rb")


@contextmanager
def stable_open(path, expected=None):
    """Yield (binary stream, file identity, validation callback) for a regular input.

    The optional ``expected`` stamp must match at open. The callback checks
    the descriptor and, on POSIX, the current path. It runs again on normal
    exit. An identity mismatch raises ChangedInput. Windows allows concurrent
    readers but denies writing or deleting a file held by this context.
    """
    path = Path(path).absolute()
    with _reader(path) as f:
        stat0 = os.fstat(f.fileno())
        if not stat.S_ISREG(stat0.st_mode):
            raise ValueError(f"expected a regular file: {path}")
        stamp = identity(stat0)
        if expected is not None and stamp != expected:
            raise ChangedInput(f"input changed since indexing: {path}")

        def check():
            # Windows pins the open file via its share mode. Check the path too
            # on POSIX, where the directory entry can be replaced while open.
            if identity(os.fstat(f.fileno())) != stamp or (
                os.name != "nt" and identity(path.stat()) != stamp
            ):
                raise ChangedInput(f"input changed during read: {path}")

        yield f, stamp, check
        check()


@contextmanager
def guard(paths):
    """Open each distinct path and yield a callback that rechecks all inputs."""
    with ExitStack() as stack:
        inputs = [stack.enter_context(stable_open(p)) for p in dict.fromkeys(paths)]

        def validate():
            for _, _, check in inputs:
                check()

        yield validate


def pread_exact(f, offset, count):
    # A private bytes buffer cannot be invalidated by a later truncate.
    """Return a private byte buffer from a byte offset without moving a shared cursor.

    Requires ``os.pread``. A short read raises ChangedInput.
    """
    if not hasattr(os, "pread"):
        raise NotImplementedError("use a private file descriptor or a guarded mapping")
    buf = os.pread(f.fileno(), count, offset)
    if len(buf) != count:
        raise ChangedInput("short positional read")
    return buf


def _commit_file(src, dest):
    if os.name == "nt":
        os.rename(src, dest)  # fails if dest exists
    else:
        os.link(src, dest)  # same filesystem, no clobber
        src.unlink()


def _wsl_directory(src, dest):
    """DrvFS lacks RENAME_NOREPLACE. Use the Windows no-overwrite move on this drive."""
    import base64
    import subprocess

    if not (sys.platform.startswith("linux") and "microsoft" in os.uname().release.lower()):
        return False
    root = dest.parent.resolve(strict=True)
    if (
        src.parent.parent.resolve(strict=True) != root
        or src.name != dest.name
        or not src.parent.name.startswith(".orca-stage-")
        or src.is_symlink()
        or src.parent.is_symlink()
        or not src.is_dir()
    ):
        raise ValueError("invalid sibling stage for WSL publication")

    def windows(p):
        result = subprocess.check_output(["wslpath", "-w", str(p)], timeout=10).decode().rstrip("\r\n")
        if result[1:3] != ":\\" or not result[:1].isalpha():
            raise OSError(errno.ENOTSUP, "no local Windows drive for atomic rename", str(p))
        return result

    source, target = windows(src.resolve(strict=True)), windows(root / dest.name)
    if source[:2].lower() != target[:2].lower():
        raise ValueError("cross-drive stage")

    # Pass path data as base64 literals. No user-provided path becomes shell syntax.
    def arg(p):
        data = base64.b64encode(p.encode("utf-16-le")).decode("ascii")
        return "([Text.Encoding]::Unicode.GetString([Convert]::FromBase64String('" + data + "')))"

    script = (
        "$ErrorActionPreference='Stop'\ntry { [IO.Directory]::Move("
        + arg(source)
        + ","
        + arg(target)
        + ") } catch { exit 1 }"
    )
    result = subprocess.run(
        ["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
    )
    if result.returncode:
        if os.path.lexists(dest):
            raise FileExistsError(errno.EEXIST, "destination already exists", str(dest))
        raise OSError(errno.EIO, "Windows directory publication failed on WSL", str(dest))
    return True


def _commit_directory(src, dest):
    if os.name == "nt":
        os.rename(src, dest)
        return
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        status = libc.renameat2(-100, os.fsencode(src), -100, os.fsencode(dest), 1)
    elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        status = libc.renamex_np(os.fsencode(src), os.fsencode(dest), 4)
    else:
        raise OSError(errno.ENOTSUP, "filesystem needs no-replace directory rename")
    if status:
        code = ctypes.get_errno()
        if code in (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP) and _wsl_directory(src, dest):
            return
        raise OSError(code, os.strerror(code), str(dest))


@contextmanager
def staged(path, *, directory=False, validate=None):
    """Yield an absent sibling-stage target. Commit with one no-replace operation."""
    target = Path(path).absolute()
    if os.path.lexists(target):
        raise FileExistsError(errno.EEXIST, "destination already exists", str(target))
    if directory:
        target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".orca-stage-") as tmp:
        scratch = Path(tmp) / target.name
        yield scratch
        if validate is not None:
            validate()
        (_commit_directory if directory else _commit_file)(scratch, target)


@contextmanager
def atomic_output(path, *, validate=None):
    """Yield a binary stream and publish its file only on successful exit.

    If provided, ``validate()`` runs after the stream closes and before
    publication. An existing destination raises FileExistsError.
    """
    with staged(path, validate=validate) as scratch:
        with scratch.open("xb") as f:
            yield f
