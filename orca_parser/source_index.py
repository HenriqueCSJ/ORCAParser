"""Shared lexical source index. Plugins declare markers and own interpretation.

An index belongs to one read-only line buffer and one frozen marker snapshot.
It is never inserted into the serialized scientific context or shared globally.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import re
from types import MappingProxyType
from typing import Iterable, Sequence


@dataclass(frozen=True)
class SourceMarker:
    key: str
    # Strings match an entire stripped line. Compiled regexes search the line.
    pattern: str | re.Pattern[str]
    ignore_case: bool = False

    @property
    def signature(self) -> tuple:
        if isinstance(self.pattern, str):
            return ("literal", self.pattern.lower() if self.ignore_case else self.pattern, self.ignore_case)
        return ("regex", self.pattern.pattern, self.pattern.flags)


@dataclass(frozen=True)
class SourceEvent:
    line: int
    groups: tuple[str | None, ...] = ()


def _ascii_folded_pattern(pattern: re.Pattern[str]) -> re.Pattern[str] | None:
    """Use literal-prefix acceleration for a conservative ASCII regex subset.

    Removing IGNORECASE after lowercasing ASCII literals/input is equivalent
    here. Classes, special groups, non-ASCII patterns and encoded characters
    keep the original engine. Captures are later sliced from the original line.
    """
    text = pattern.pattern
    if not pattern.flags & re.I or pattern.flags & ~(re.I | re.UNICODE) or not text.isascii() or "[" in text:
        return None
    translated = []
    position = 0
    while position < len(text):
        char = text[position]
        if text.startswith("(?", position) and not text.startswith("(?:", position):
            return None
        if char == "\\":
            position += 1
            escaped = text[position]
            if escaped.isdigit() or (escaped.isalpha() and escaped not in "sSdDwWbBAZtnrfva"):
                return None
            translated.extend(("\\", escaped))
        else:
            translated.append(char.lower())
        position += 1
    return re.compile("".join(translated), pattern.flags & ~re.I)


class SourceIndex:
    """Index declared headers once; queries use immutable tuples/binary search."""

    def __init__(self, lines: Sequence[str], markers: Iterable[SourceMarker]):
        self._source = lines
        self._length = len(lines)
        definitions: dict[str, SourceMarker] = {}
        for marker in tuple(markers):
            if not isinstance(marker.key, str) or not marker.key or not isinstance(marker.pattern, (str, re.Pattern)):
                raise ValueError("Source markers need a nonempty key and literal or compiled pattern.")
            if isinstance(marker.pattern, re.Pattern) and (not isinstance(marker.pattern.pattern, str) or marker.ignore_case):
                raise ValueError(f"{marker.key}: compiled markers use string patterns and their own case flags.")
            if isinstance(marker.pattern, str) and (not marker.pattern or marker.pattern != marker.pattern.strip()):
                raise ValueError(f"{marker.key}: literal source marker must be a nonempty stripped line.")
            previous = definitions.get(marker.key)
            if previous is not None and previous.signature != marker.signature:
                raise ValueError(f"Conflicting source marker: {marker.key}")
            definitions[marker.key] = marker
        sensitive: dict[str, list[str]] = {}
        folded: dict[str, list[str]] = {}
        patterns: dict[tuple, tuple[re.Pattern[str], list[str]]] = {}
        events: dict[str, list[SourceEvent]] = {key: [] for key in definitions}
        for marker in definitions.values():
            if isinstance(marker.pattern, str):
                target = folded if marker.ignore_case else sensitive
                key = marker.pattern.lower() if marker.ignore_case else marker.pattern
                target.setdefault(key, []).append(marker.key)
            else:
                pattern, keys = patterns.setdefault(marker.signature, (marker.pattern, []))
                keys.append(marker.key)
        if definitions:
            regexes = tuple((pattern, _ascii_folded_pattern(pattern), keys) for pattern, keys in patterns.values())
            needs_fold = bool(folded) or any(fast is not None for _, fast, _ in regexes)
            for number, line in enumerate(lines):
                folded_line = line.lower() if needs_fold and line.isascii() else None
                if sensitive or folded:
                    stripped = line.strip()
                    for key in sensitive.get(stripped, ()):
                        events[key].append(SourceEvent(number))
                    if folded:
                        folded_key = folded_line.strip() if folded_line is not None else stripped.lower()
                        for key in folded.get(folded_key, ()):
                            events[key].append(SourceEvent(number))
                for pattern, fast, keys in regexes:
                    fast_input = fast is not None and folded_line is not None
                    match = fast.search(folded_line) if fast_input else pattern.search(line)
                    if match:
                        groups = tuple(line[match.start(i):match.end(i)] if match.start(i) >= 0 else None
                            for i in range(1, pattern.groups + 1)) if fast_input else match.groups()
                        event = SourceEvent(number, groups)
                        for key in keys:
                            events[key].append(event)
        if len(lines) != self._length:
            raise ValueError("Source lines changed while the source index was built.")
        self._definitions = MappingProxyType(definitions)
        self._events = MappingProxyType({key: tuple(value) for key, value in events.items()})
        self._positions = MappingProxyType({key: tuple(event.line for event in value) for key, value in self._events.items()})

    def applies_to(self, lines: Sequence[str]) -> bool:
        """Slices/new inputs never inherit absolute coordinates from another buffer."""
        return lines is self._source and len(lines) == self._length

    def supports(self, markers: Iterable[SourceMarker]) -> bool:
        return all(marker.key in self._definitions and self._definitions[marker.key].signature == marker.signature for marker in markers)

    def events(self, key: str) -> tuple[SourceEvent, ...]:
        return self._events[key]

    def count_through(self, key: str, line: int) -> int:
        return bisect_right(self._positions[key], line)

    def at_or_before(self, key: str, line: int) -> SourceEvent | None:
        position = self.count_through(key, line) - 1
        return self._events[key][position] if position >= 0 else None

    def first(self, key: str) -> SourceEvent | None:
        return self._events[key][0] if self._events[key] else None
