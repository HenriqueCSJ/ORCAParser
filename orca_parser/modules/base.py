"""
Base class for all ORCA output parsing modules.
Each module is responsible for extracting one logical section of the output.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from ..source_index import SourceIndex, SourceMarker
from ..source_inputs import SourceInputs


class BaseModule(ABC):
    """
    Abstract base class for all parser modules.

    To add a new property/section, subclass BaseModule, implement `parse()`,
    and either:

    * export a ``PLUGIN_BUNDLE`` from a module discovered under
      ``orca_parser.modules``, or
    * register the section manually through
      ``orca_parser.parser_section_registry``.

    The explicit plugin-bundle path is the preferred development workflow
    because it lets one module announce its parser section, aliases, output
    hooks, options, and docs metadata without editing central orchestrators.
    """

    # Override in subclasses to give a human-readable name
    name: str = "base"

    def __init__(self, context: Dict[str, Any]):
        """
        Parameters
        ----------
        context : dict
            Shared context dict populated by the parser, carrying flags such as
            'is_uhf', 'has_symmetry', 'scf_type', etc.
        """
        self.context = context
        self.source_index: SourceIndex | None = None
        self.source_inputs: SourceInputs | None = None

    def bind_source_inputs(self, inputs: SourceInputs | None) -> None:
        """Receive the parse's optional immutable external-file reader."""
        self.source_inputs = inputs

    def bind_source_index(self, source_index: SourceIndex) -> None:
        """Receive the parser's shared, read-only lexical index."""
        self.source_index = source_index

    def source_index_for(self, lines, markers: tuple[SourceMarker, ...]) -> SourceIndex:
        """Direct module callers receive an isolated index with the same semantics."""
        current = self.source_index
        if current is None or not current.applies_to(lines) or not current.supports(markers):
            current = SourceIndex(lines, markers)
            self.source_index = current
        return current

    @abstractmethod
    def parse(self, lines: list[str]) -> Optional[Dict[str, Any]]:
        """
        Parse the relevant section(s) from the full list of output lines.

        Parameters
        ----------
        lines : list[str]
            All lines of the ORCA output file (already stripped of newlines).
            This shared buffer is read-only throughout parsing. Keep extracted
            values in the returned payload; never edit source lines in place.

        Returns
        -------
        dict or None
            Parsed data, or None if this section is not present.
        """

    # ------------------------------------------------------------------ #
    # Utility helpers available to all subclasses                         #
    # ------------------------------------------------------------------ #

    @staticmethod
    def find_line(lines: list[str], pattern: str, start: int = 0) -> int:
        """Return index of first line containing *pattern* (case-insensitive) at or after *start*, else -1."""
        pat = pattern.lower()
        for i in range(start, len(lines)):
            if pat in lines[i].lower():
                return i
        return -1

    @staticmethod
    def find_all_lines(lines: list[str], pattern: str) -> list[int]:
        """Return list of all line indices containing *pattern* (case-insensitive)."""
        pat = pattern.lower()
        return [i for i, ln in enumerate(lines) if pat in ln.lower()]

    @staticmethod
    def find_last_line(lines: list[str], pattern: str) -> int:
        """Return index of last line containing *pattern* (case-insensitive), else -1."""
        pat = pattern.lower()
        for i in range(len(lines) - 1, -1, -1):
            if pat in lines[i].lower():
                return i
        return -1

    @staticmethod
    def find_last_line_exact(
        lines: list[str],
        pattern: str,
        start: int = 0,
    ) -> int:
        """Return index of last line whose stripped text equals *pattern* (case-insensitive), else -1."""
        pat = pattern.strip().lower()
        for i in range(len(lines) - 1, start - 1, -1):
            if lines[i].strip().lower() == pat:
                return i
        return -1

    @staticmethod
    def safe_float(value: str) -> Optional[float]:
        try:
            return float(value)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def safe_int(value: str) -> Optional[int]:
        try:
            return int(value)
        except (ValueError, TypeError):
            return None
