"""Shared, collision-safe output names for parser and Workbench batches."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence


@contextmanager
def reserve_output_stem(directory: Path, stem: str, suffixes: Sequence[str]) -> Iterator[str]:
    """Reserve a fresh export family without replacing existing files.

    A directory lock also prevents two Workbench/CLI processes from choosing
    the same name before either has written its first output. A stale lock is
    treated as occupied; no existing file or directory is removed.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        tail = "" if number == 1 else f"__{number}"
        candidate = f"{stem[:200 - len(tail)]}{tail}"
        lock = directory / f".{candidate}.orcaparser-export.lock"
        try:
            lock.mkdir()
        except FileExistsError:
            number += 1
            continue
        try:
            names = {entry.name.casefold() for entry in directory.iterdir()}
            if any(f"{candidate}{suffix}".casefold() in names for suffix in suffixes):
                number += 1
                continue
            yield candidate
            return
        finally:
            lock.rmdir()


def _safe_output_component(value: str) -> str:
    cleaned = "".join(
        character if character.isalnum() or character in {"-", "_", "."} else "_"
        for character in value
    ).strip("_.")
    return cleaned or "job"


def build_output_stems(files: Sequence[Path], *, flat_outdir: bool) -> list[str]:
    """Keep unique names and disambiguate collisions within each destination.

    Repeated stems prefer the shortest unique parent-path suffix. When even
    the complete parent is identical (for example, ``job.out``/``job.log``),
    add the input extension and, if necessary, a numbered suffix. Reserve all
    original names before allocating replacements so a generated name cannot
    overwrite an otherwise unique input's output.
    """
    stems = [path.stem for path in files]
    destinations: dict[str, list[int]] = {}
    for index, path in enumerate(files):
        destination = "" if flat_outdir else str(path.parent.resolve()).casefold()
        destinations.setdefault(destination, []).append(index)

    for destination_indices in destinations.values():
        groups: dict[str, list[int]] = {}
        for index in destination_indices:
            groups.setdefault(stems[index].casefold(), []).append(index)
        reserved = {stems[index].casefold() for index in destination_indices}
        for indices in groups.values():
            if len(indices) < 2:
                continue
            parents = {index: files[index].parent.parts for index in indices}
            depths = {index: min(1, len(parents[index])) for index in indices}
            while True:
                candidates = {
                    index: "__".join([
                        *(_safe_output_component(part) for part in parents[index][len(parents[index]) - depths[index]:]),
                        _safe_output_component(files[index].stem),
                    ])
                    for index in indices
                }
                counts = Counter(candidate.casefold() for candidate in candidates.values())
                parent_variants: dict[str, set[tuple[str, ...]]] = {}
                for index, candidate in candidates.items():
                    parent_variants.setdefault(candidate.casefold(), set()).add(
                        tuple(_safe_output_component(part).casefold() for part in parents[index])
                    )
                extend = [
                    index for index in indices
                    if counts[candidates[index].casefold()] > 1
                    and len(parent_variants[candidates[index].casefold()]) > 1
                    and depths[index] < len(parents[index])
                ]
                if not extend:
                    break
                for index in extend:
                    depths[index] += 1

            for index in sorted(indices, key=lambda item: str(files[item]).casefold()):
                candidate = candidates[index]
                if counts[candidate.casefold()] > 1:
                    candidate += "__" + _safe_output_component(files[index].suffix.lstrip("."))
                # Prefixes can exceed a filesystem's component limit even when
                # every input component is valid. Leave room for export suffixes.
                candidate = candidate[-200:]
                base = candidate
                suffix = 2
                while candidate.casefold() in reserved:
                    tail = f"__{suffix}"
                    candidate = f"{base[:200 - len(tail)]}{tail}"
                    suffix += 1
                stems[index] = candidate
                reserved.add(candidate.casefold())
    return stems
