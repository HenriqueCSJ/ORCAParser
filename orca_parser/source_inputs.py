"""Immutable file reads and replayable dependencies for cache-aware plugins.

Scientific modules still own interpretation. This owner records only the bytes,
directory matches and size/type metadata they actually consume. It never hashes
large density/cube contents when a plugin only asks for their inventory metadata.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import stat
from typing import Any


class SourceChangedError(OSError):
    """A source changed while a calculation snapshot was being prepared."""


def _stamp(path: Path) -> tuple[int, ...]:
    item = path.stat()
    return (item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns, item.st_ctime_ns, item.st_mode)


@dataclass(frozen=True)
class ContentFingerprint:
    path: str
    size: int
    sha256: str
    resolved_path: str


def fingerprint_file(path: str | Path) -> ContentFingerprint:
    """Hash actual bytes, checking replacement/growth around the streaming read."""
    path = Path(path).absolute()
    before = _stamp(path)
    resolved = str(path.resolve())
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            digest.update(chunk)
    if before != _stamp(path) or size != before[2] or resolved != str(path.resolve()):
        raise SourceChangedError("Output or companion files changed while being read. Open them again when writing has finished.")
    return ContentFingerprint(str(path), size, digest.hexdigest(), resolved)


@dataclass(frozen=True)
class InputRecord:
    kind: str
    path: str
    expected: tuple[Any, ...]
    pattern: str = ""


@dataclass(frozen=True)
class FileInfo:
    exists: bool
    is_file: bool
    size_bytes: int


def _file_info(path: Path) -> FileInfo:
    try:
        item = path.stat()
        return FileInfo(True, stat.S_ISREG(item.st_mode), item.st_size)
    except (FileNotFoundError, NotADirectoryError):
        return FileInfo(False, False, 0)


def _glob_names(path: Path, pattern: str) -> tuple[str, ...]:
    return tuple(item.relative_to(path).as_posix() for item in path.glob(pattern))


def inputs_match(records: tuple[InputRecord, ...]) -> bool:
    """Revalidate content last, after companion inventories have been checked."""
    try:
        for record in sorted(records, key=lambda item: {"content": 1, "primary": 2}.get(item.kind, 0)):
            path = Path(record.path)
            if record.kind in {"content", "primary"}:
                actual = fingerprint_file(path)
                value = (actual.size, actual.sha256, actual.resolved_path)
            elif record.kind == "metadata":
                info = _file_info(path)
                value = (info.exists, info.is_file, info.size_bytes)
            elif record.kind == "glob":
                value = _glob_names(path, record.pattern)
            else:
                return False
            if value != record.expected:
                return False
        return True
    except OSError:
        return False


class SourceInputs:
    """One parse's frozen reads; buffers are released after publication.

    Cache-opted plugins must route external reads through this owner. Missing
    files and glob inventories are dependencies too. Metadata requests expose
    only existence/type/size; access times are deliberately outside this API.
    """
    def __init__(self, primary: ContentFingerprint, *, working_directory: Path | None = None):
        self.primary = primary
        self.working_directory = Path.cwd() if working_directory is None else Path(working_directory).absolute()
        self.cacheable = True
        self.changed = False
        self._records: dict[tuple[str, str, str], InputRecord] = {}
        self._bytes: dict[str, bytes] = {}
        self._text: dict[tuple[str, str, str], str] = {}
        self._lines: dict[str, list[str]] = {}
        self._info: dict[str, FileInfo] = {}
        self._record("primary", Path(primary.path), (primary.size, primary.sha256, primary.resolved_path))

    def absolute_path(self, path: str | Path) -> Path:
        path = Path(path)
        # Preserve symlink/.. semantics while pinning relative IO to this open.
        return path if path.is_absolute() else self.working_directory / path

    def _record(self, kind: str, path: Path, expected: tuple, pattern="") -> None:
        self._records[(kind, str(path), pattern)] = InputRecord(kind, str(path), expected, pattern)

    def read_bytes(self, path: str | Path) -> bytes:
        path = self.absolute_path(path)
        name = str(path)
        if name not in self._bytes:
            try:
                before = _stamp(path)
                resolved = str(path.resolve())
                data = path.read_bytes()
                if before != _stamp(path) or len(data) != before[2] or resolved != str(path.resolve()):
                    raise SourceChangedError("Output or companion files changed while being read. Open them again when writing has finished.")
            except OSError as exc:
                self.cacheable = False
                self.changed |= isinstance(exc, SourceChangedError)
                raise
            digest = hashlib.sha256(data).hexdigest()
            if name == self.primary.path and (len(data), digest, resolved) != (self.primary.size, self.primary.sha256, self.primary.resolved_path):
                self.changed = True
                raise SourceChangedError("The output changed before parsing. Open it again when writing has finished.")
            self._record("primary" if name == self.primary.path else "content", path, (len(data), digest, resolved))
            self._bytes[name] = data
        return self._bytes[name]

    def read_lines(self, path: str | Path) -> list[str]:
        name = str(self.absolute_path(path))
        if name in self._lines:
            return self._lines[name]
        data = self.read_bytes(path)
        with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8", errors="replace", newline=None) as stream:
            lines = [line.rstrip("\n") for line in stream]
        # The parser owns these strings. Do not retain an additional raw copy.
        if name == self.primary.path:
            self._bytes.pop(name, None)
        self._lines[name] = lines
        return lines

    def read_text(self, path: str | Path, *, encoding="utf-8", errors="replace") -> str:
        name = str(self.absolute_path(path))
        key = (name, encoding, errors)
        if key not in self._text:
            with io.TextIOWrapper(io.BytesIO(self.read_bytes(path)), encoding=encoding, errors=errors, newline=None) as stream:
                self._text[key] = stream.read()
        return self._text[key]

    def info(self, path: str | Path) -> FileInfo:
        path = self.absolute_path(path)
        name = str(path)
        if name not in self._info:
            try:
                info = _file_info(path)
            except OSError:
                self.cacheable = False
                raise
            self._info[name] = info
            self._record("metadata", path, (info.exists, info.is_file, info.size_bytes))
        return self._info[name]

    def exists(self, path: str | Path) -> bool:
        return self.info(path).exists

    def is_file(self, path: str | Path) -> bool:
        return self.info(path).is_file

    def glob(self, directory: str | Path, pattern: str) -> tuple[Path, ...]:
        directory = Path(directory)
        absolute = self.absolute_path(directory)
        key = ("glob", str(absolute), pattern)
        if key not in self._records:
            try:
                names = _glob_names(absolute, pattern)
            except OSError:
                self.cacheable = False
                raise
            self._record("glob", absolute, names, pattern)
        return tuple(directory / name for name in self._records[key].expected)

    def dependencies(self) -> tuple[InputRecord, ...]:
        return tuple(self._records.values())

    def adopt_dependencies(self, records: tuple[InputRecord, ...], *, cacheable: bool) -> None:
        """Merge a trusted worker's observations without replacing this primary.

        The parent still revalidates every observation before publication. A
        worker cannot replace the content identity that admitted its request.
        """
        primary = self._records[("primary", self.primary.path, "")]
        if primary not in records:
            self.changed = True
            raise SourceChangedError("Worker output does not match the admitted source snapshot.")
        for record in records:
            key = (record.kind, record.path, record.pattern)
            previous = self._records.get(key)
            if previous is not None and previous != record:
                self.changed = True
                raise SourceChangedError("Input observations changed across the worker boundary.")
            self._records[key] = record
        self.cacheable &= cacheable

    def release_buffers(self) -> None:
        self._bytes.clear()
        self._text.clear()
        self._lines.clear()
        self._info.clear()
