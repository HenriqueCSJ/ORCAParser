"""Shared parser-section plugin contracts.

These small dataclasses used to live inside ``parser_section_registry.py``.
That worked while only the central registry created built-in sections, but it
created an awkward circular-import trap once built-in parser modules started
exporting their own ``PLUGIN_BUNDLE`` declarations.

Keeping the contracts in a neutral module lets:

* parser modules declare their own parser-section contributions
* the parser registry stay focused on registration / resolution behavior
* plugin bundles reuse the same types without importing registry internals
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, TYPE_CHECKING

from .source_index import SourceMarker

if TYPE_CHECKING:
    from .modules.base import BaseModule


@dataclass(frozen=True)
class ParserSectionPlugin:
    """Plugin-like definition of one parser section.

    A section plugin answers one parser-core question:

        "Which module owns this logical output section?"

    The parser uses the section key, module class, core inclusion flag and
    optional lexical markers. Markers share source-location work; the owning
    module still interprets every event. Registration order is parse order.
    """

    key: str
    module_class: type["BaseModule"]
    always_include: bool = False
    source_markers: tuple[SourceMarker, ...] = ()

    def __post_init__(self) -> None:
        # A caller-provided list cannot change the declarations of a live parse.
        object.__setattr__(self, "source_markers", tuple(self.source_markers))


@dataclass(frozen=True)
class ParserSectionAlias:
    """Named expansion for one or more parser sections."""

    name: str
    section_keys: Sequence[str]
